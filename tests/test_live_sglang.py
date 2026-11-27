"""Zero-GPU local unit, integration & S2-R2 fault-injection tests for Step-2 live SGLang adapter and Path D."""
from __future__ import annotations

from dataclasses import replace as dataclass_replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
import pathlib
import sqlite3
import sys
import tarfile
import threading
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from gateaudit.appworld_pool import (
    APPWORLD_DB_STATE_DIGEST_VERSION,
    APPWORLD_TRANSCRIPT_DIGEST_VERSION,
    LOCAL_STATE_DIGEST_VERSION,
    OFFICIAL_APPWORLD_APPS,
    IsolatedAppWorldPool,
    compute_appworld_db_state_digest_with_kind,
    compute_sqlite_connection_canonical_hash,
    make_synthetic_appworld_split,
)
from gateaudit.forking import verify_fork_equivalence
from gateaudit.harnesses import (
    MockTestTokenizer,
    compute_harness_roster_sha256,
    make_default_full_harnesses,
    make_default_p1_harnesses,
)
from gateaudit.live_sglang import (
    SGLangAppWorldBackend,
    SGLangHTTPClient,
    WallClockWatchdog,
    compute_parser_sha256,
    compute_prompt_protocol_sha256,
    extract_dev_only_appworld_tar,
    extract_python_action,
    format_appworld_task_instruction,
    load_real_appworld_tasks,
    make_path_d_scaffold_harnesses,
    make_v2_full_harnesses,
    rank_path_d_families,
    run_parallel_forked_cohort,
    run_parallel_independent_cohort,
    strip_thinking_prefix,
    verify_distinct_turn1_prompts,
)
from gateaudit.runner import BackendCapabilityError, ProtectedSplitComplianceError, run_sealed_cohort_policy
from gateaudit.selector import ProspectiveSelectorModel, ServingCostModel, fit_transition_model_from_dev

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.h100_driver import (
    AllocationDeadlineReached,
    _estimate_standalone_family_seconds,
    _load_checkpoint_map,
    _run_path_d_pilot,
    load_pinned_qwen3_tokenizer,
    run_checked_isolation_and_reset_probe,
)
from gateaudit.spend_guard import (
    AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR,
    HARD_MAX_PATH_D_ALLOC_MIN,
    apply_post_run_billing_compliance,
    assert_post_run_cli_success,
    bootstrap_spend_ledger,
    build_volume_admission_ticket,
    claim_volume_admission_ticket,
    compute_authoritative_exposure_exact,
    compute_authoritative_exposure_usd,
    compute_ledger_state_sha256,
    parse_and_validate_modal_billing,
    parse_post_run_modal_billing_best_effort,
    platform_timeout_seconds_for_mode,
    reconcile_path_d_spend_slot,
    reconcile_with_owner_terminal_evidence,
    reserve_path_d_spend_slot,
    validate_launch_limits,
    write_volume_terminal_marker,
)


def _make_raw_pre_snapshot(
    remaining_free_credit_usd: Union[str, float, int],
    *,
    rate_h100: str = "3.95000",
    rate_cpu: str = "0.04730",
    rate_mem: str = "0.00800",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build a valid raw Modal billing summary + rates matching `remaining_free_credit_usd` under $30 grant."""
    from decimal import Decimal as _Dec

    rem_dec = _Dec(str(remaining_free_credit_usd))
    used_dec = max(_Dec("0.01"), _Dec("30.00") - rem_dec)
    raw_sum = {
        "metered_cost": f"{used_dec:.8f}",
        "billed_cost": "0.00000000",
        "adjustments": {
            "credits": f"-{used_dec:.8f}",
            "free_storage": "0.00000000",
            "network_egress_allowance": "0.00000000",
            "plan_cost": "0.00000000",
        },
        "metered_cost_breakdown": {
            "ephemeral_apps": f"{used_dec:.8f}",
            "deployed_apps": "0.00000000",
            "volumes": "0.00000000",
        },
    }
    raw_rates = {
        "gpu_hour_cost_h100": rate_h100,
        "cpu_hour_cost": rate_cpu,
        "mem_gib_hour_cost": rate_mem,
    }
    return raw_sum, raw_rates


def _make_verified_billing_evidence(
    ledger_path: pathlib.Path,
    attempt_id: str,
    *,
    cost_str: str,
    app_id: Optional[str] = None,
    guard_root: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Build valid attempt-bound, cycle-bound, closed-hour post-run billing evidence matching `ledger_path`."""
    import datetime as _dt
    from decimal import Decimal as _Dec

    raw_l = json.loads(ledger_path.read_text(encoding="utf-8"))
    rec = raw_l["attempts"][attempt_id]
    pre_q_str = str(rec["billing_pre_queried_utc"])
    pre_dt = _dt.datetime.strptime(pre_q_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
    cl_str = str(rec["claimed_utc"])
    cl_dt = _dt.datetime.strptime(cl_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
    term_dt = cl_dt
    alloc_start_dt: Optional[_dt.datetime] = None
    tm_app_id: Optional[str] = None
    eff_gr = guard_root if guard_root is not None else ledger_path.parent
    tm_path = eff_gr / "terminal" / f"{attempt_id}.json"
    if tm_path.is_file():
        tm_obj = json.loads(tm_path.read_text(encoding="utf-8"))
        if isinstance(tm_obj, dict):
            if isinstance(tm_obj.get("modal_app_id"), str) and tm_obj["modal_app_id"].strip():
                tm_app_id = tm_obj["modal_app_id"].strip()
            if isinstance(tm_obj.get("terminal_utc"), str):
                try:
                    term_dt = _dt.datetime.strptime(tm_obj["terminal_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
                        tzinfo=_dt.timezone.utc
                    )
                except ValueError:
                    pass
            if isinstance(tm_obj.get("alloc_start_utc"), str):
                try:
                    alloc_start_dt = _dt.datetime.strptime(tm_obj["alloc_start_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
                        tzinfo=_dt.timezone.utc
                    )
                except ValueError:
                    pass
    run_start_dt = max(pre_dt + _dt.timedelta(seconds=5), cl_dt)
    if alloc_start_dt is not None:
        run_start_dt = min(run_start_dt, alloc_start_dt)
    run_finish_dt = max(run_start_dt + _dt.timedelta(seconds=30), term_dt)
    # Closed UTC hour boundary = next whole UTC hour after run_finish_dt
    closed_hr_dt = run_finish_dt.replace(minute=0, second=0, microsecond=0) + _dt.timedelta(hours=1)
    post_start_dt = closed_hr_dt + _dt.timedelta(seconds=5)
    post_end_dt = post_start_dt + _dt.timedelta(seconds=2)

    rem_dec = _Dec(str(rec["remaining_free_credit_usd_exact"]))
    cost_dec = _Dec(str(cost_str))
    if isinstance(rec.get("billing_pre_raw_summary"), dict) and isinstance(rec.get("billing_pre_rates"), dict):
        sum_pre = json.loads(json.dumps(rec["billing_pre_raw_summary"]))
        rates = json.loads(json.dumps(rec["billing_pre_rates"]))
        pre_comp = _Dec(str(sum_pre["metered_cost_breakdown"]["ephemeral_apps"]))
    else:
        pre_comp = max(_Dec("0.01"), _Dec("30.00") - rem_dec)
        if pre_comp + cost_dec > _Dec("29.50"):
            pre_comp = max(_Dec("0.01"), _Dec("29.50") - cost_dec)
        rates = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.04730", "mem_gib_hour_cost": "0.00800"}
        sum_pre = {
            "metered_cost": f"{pre_comp:.8f}",
            "billed_cost": "0.00000000",
            "adjustments": {
                "credits": f"-{pre_comp:.8f}",
                "free_storage": "0.00000000",
                "network_egress_allowance": "0.00000000",
                "plan_cost": "0.00000000",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": f"{pre_comp:.8f}",
                "deployed_apps": "0.00000000",
                "volumes": "0.00000000",
            },
        }
    post_comp = pre_comp + cost_dec

    b_pre = parse_and_validate_modal_billing(
        sum_pre,
        rates,
        platform_timeout_s=int(rec["platform_timeout_s"]),
        now_utc=pre_dt,
    )
    b_pre["queried_started_utc"] = pre_q_str

    sum_post = {
        "metered_cost": f"{post_comp:.8f}",
        "billed_cost": "0.00000000",
        "adjustments": {
            "credits": f"-{post_comp:.8f}",
            "free_storage": "0.00000000",
            "network_egress_allowance": "0.00000000",
            "plan_cost": "0.00000000",
        },
        "metered_cost_breakdown": {
            "ephemeral_apps": f"{post_comp:.8f}",
            "deployed_apps": "0.00000000",
            "volumes": "0.00000000",
        },
    }
    b_post, post_err = parse_post_run_modal_billing_best_effort(
        summary_obj=sum_post,
        summary_started_utc=post_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        summary_queried_utc=post_end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        rates_obj=rates,
    )
    assert post_err is None and b_post is not None
    eff_app_id = app_id or tm_app_id or rec.get("modal_app_id") or f"ap-{attempt_id}"
    # Build hourly resource rows covering every UTC hour from run_start_dt to run_finish_dt
    hr_cur = run_start_dt.replace(minute=0, second=0, microsecond=0)
    hr_end = run_finish_dt.replace(minute=0, second=0, microsecond=0)
    hours: List[_dt.datetime] = []
    while hr_cur <= hr_end:
        hours.append(hr_cur)
        hr_cur += _dt.timedelta(hours=1)
    # Split total cost across hours cleanly (exact sum == cost_dec!)
    rows: List[Dict[str, Any]] = []
    tiny = _Dec("0.01")
    extra_hours_total = tiny * 3 * max(0, len(hours) - 1)
    first_h100 = cost_dec - _Dec("0.02") - extra_hours_total
    if first_h100 <= _Dec("0"):
        first_h100 = cost_dec
        rows.append({"object_id": eff_app_id, "interval_start": hours[0].strftime("%Y-%m-%dT%H:%M:%S"), "resource": "H100", "cost": str(first_h100)})
    else:
        for idx_h, h_dt in enumerate(hours):
            iso_h = h_dt.strftime("%Y-%m-%dT%H:%M:%S")
            if idx_h == 0:
                rows.extend([
                    {"object_id": eff_app_id, "interval_start": iso_h, "resource": "H100", "cost": str(first_h100)},
                    {"object_id": eff_app_id, "interval_start": iso_h, "resource": "CPU", "cost": "0.01"},
                    {"object_id": eff_app_id, "interval_start": iso_h, "resource": "Memory", "cost": "0.01"},
                ])
            else:
                rows.extend([
                    {"object_id": eff_app_id, "interval_start": iso_h, "resource": "H100", "cost": "0.01"},
                    {"object_id": eff_app_id, "interval_start": iso_h, "resource": "CPU", "cost": "0.01"},
                    {"object_id": eff_app_id, "interval_start": iso_h, "resource": "Memory", "cost": "0.01"},
                ])
    return {
        "attempt_id": attempt_id,
        "app_id": eff_app_id,
        "billing_pre": b_pre,
        "billing_post": b_post,
        "billing_error": None,
        "billing_report_rows": rows,
        "billing_report_error": None,
        "run_started_utc": run_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_finished_utc": run_finish_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "container_min_cost_usd": "0.01",
    }


class _LocalMockSGLangServer:
    """In-process loopback HTTP server emulating SGLang /health, /flush_cache, and /generate."""

    def __init__(
        self,
        policy_fn: Callable[[Tuple[int, ...], Dict[str, Any]], Tuple[str, int]],
        *,
        omit_output_ids: bool = False,
        omit_meta_keys: Tuple[str, ...] = (),
        fail_flush: bool = False,
        flush_status_code: int = 200,
        flush_payload: Any = None,
        flush_payload_seq: Optional[List[Any]] = None,
        flush_redirect_seq: Optional[List[Optional[Tuple[int, str]]]] = None,
        broken_flush_eviction: bool = False,
        finish_reason_type: str = "stop",
        fail_on_call_index: Optional[int] = None,
        override_prompt_tokens: Optional[int] = None,
        override_cached_tokens: Optional[int] = None,
        override_output_ids: Optional[List[int]] = None,
        raw_generate_body: Optional[str] = None,
    ) -> None:
        self._policy_fn = policy_fn
        self._omit_output_ids = omit_output_ids
        self._omit_meta_keys = set(omit_meta_keys)
        self._fail_flush = fail_flush
        self._flush_status_code = flush_status_code
        self._flush_payload = flush_payload
        self._flush_payload_seq = list(flush_payload_seq) if flush_payload_seq is not None else None
        self._flush_redirect_seq = list(flush_redirect_seq) if flush_redirect_seq is not None else None
        self._broken_flush_eviction = broken_flush_eviction
        self._finish_reason_type = finish_reason_type
        self._fail_on_call_index = fail_on_call_index
        self._override_prompt_tokens = override_prompt_tokens
        self._override_cached_tokens = override_cached_tokens
        self._override_output_ids = list(override_output_ids) if override_output_ids is not None else None
        self._raw_generate_body = raw_generate_body
        self.flush_count = 0
        self.seen_requests: List[Dict[str, Any]] = []
        self._seen_prefixes: List[Tuple[int, ...]] = []
        self._lock = threading.Lock()
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path in ("/health", "/health_generate"):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                req = json.loads(body) if body.strip() else {}
                if self.path == "/flush_cache":
                    if outer._fail_flush:
                        self.send_response(500)
                        self.end_headers()
                        self.wfile.write(b'{"error":"flush_failed"}')
                        return
                    with outer._lock:
                        outer.flush_count += 1
                        f_idx = outer.flush_count
                        redir = (
                            outer._flush_redirect_seq[f_idx - 1]
                            if (outer._flush_redirect_seq is not None and f_idx <= len(outer._flush_redirect_seq))
                            else None
                        )
                        if redir is None and not outer._broken_flush_eviction:
                            outer._seen_prefixes.clear()
                    if redir is not None:
                        rc_code, loc = redir
                        self.send_response(rc_code)
                        self.send_header("Location", loc)
                        self.end_headers()
                        return
                    if outer._flush_payload_seq is not None and f_idx <= len(outer._flush_payload_seq):
                        payload = outer._flush_payload_seq[f_idx - 1]
                    elif outer._flush_payload is not None:
                        payload = outer._flush_payload
                    else:
                        payload = {"flushed": True}
                    raw_f = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
                    self.send_response(outer._flush_status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw_f)))
                    self.end_headers()
                    self.wfile.write(raw_f)
                    return
                if self.path == "/generate":
                    in_ids = tuple(int(x) for x in req["input_ids"])
                    sp = req.get("sampling_params", {})
                    with outer._lock:
                        call_idx = len(outer.seen_requests) + 1
                        outer.seen_requests.append(req)
                        if outer._fail_on_call_index is not None and call_idx == outer._fail_on_call_index:
                            self.send_response(500)
                            self.end_headers()
                            self.wfile.write(b'{"error":"injected_server_fault"}')
                            return
                        best_hit = 0
                        for prev in outer._seen_prefixes:
                            n = min(len(prev), len(in_ids))
                            k = 0
                            while k < n and prev[k] == in_ids[k]:
                                k += 1
                            if k > best_hit:
                                best_hit = k
                        outer._seen_prefixes.append(in_ids)
                    if outer._raw_generate_body is not None:
                        raw = outer._raw_generate_body.encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                    text, override_comp = outer._policy_fn(in_ids, sp)
                    max_new = int(sp.get("max_new_tokens", 1024))
                    out_ids = (
                        list(outer._override_output_ids)
                        if outer._override_output_ids is not None
                        else ([int(b) for b in text.encode("utf-8")][:max_new] or [0])
                    )
                    comp_toks = override_comp if override_comp > 0 else len(out_ids)
                    meta: Dict[str, Any] = {
                        "prompt_tokens": outer._override_prompt_tokens if outer._override_prompt_tokens is not None else len(in_ids),
                        "completion_tokens": comp_toks,
                        "cached_tokens": outer._override_cached_tokens if outer._override_cached_tokens is not None else best_hit,
                        "finish_reason": {"type": outer._finish_reason_type},
                        "total_retractions": 0,
                    }
                    for k_om in outer._omit_meta_keys:
                        meta.pop(k_om, None)
                    resp: Dict[str, Any] = {"text": text, "meta_info": meta}
                    if not outer._omit_output_ids:
                        resp["output_ids"] = out_ids
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._srv.server_port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> "_LocalMockSGLangServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


def test_action_extractor_and_thinking_strip() -> None:
    txt1 = "<think>\nMaybe try ```python\nrm_bad()\n```\n</think>\nTASK_COMPLETE"
    vis1, trunc1 = strip_thinking_prefix(txt1)
    assert vis1 == "TASK_COMPLETE" and trunc1 is False
    assert extract_python_action(txt1) is None

    txt2 = "<think>\nLet's run:\n```python\nprint(1)\n```\nStill thinking..."
    vis2, trunc2 = strip_thinking_prefix(txt2)
    assert vis2 == "" and trunc2 is True
    assert extract_python_action(txt2) is None

    txt3 = "<think>\nNeed to check playlists.\n</think>\n```python\nx = 1 + 1\nprint(x)\n```\n"
    assert extract_python_action(txt3) == "x = 1 + 1\nprint(x)"
    assert len(compute_parser_sha256()) == 64


def test_cumulative_spend_ledger_admission_tickets_and_launch_limits(tmp_path: pathlib.Path) -> None:
    # P0-1 & P0-2 (S2-R3): 114m cap ($8.9536 <= $9.00), preflight <= 10m, ambiguous_remote_disconnect lockout,
    # AND single-use Volume admission ticket (`O_CREAT | O_EXCL`) refusing replay/bypass!
    assert HARD_MAX_PATH_D_ALLOC_MIN == 114
    assert platform_timeout_seconds_for_mode("path_d_pilot") == 6840
    assert platform_timeout_seconds_for_mode("preflight") == 600
    assert (6840 / 3600.0) * 4.7124 < 9.00

    for bad_mins in (0, -1, 115, 116, True, 10.5):
        with pytest.raises(ValueError):
            validate_launch_limits(
                mode="path_d_pilot", max_allocation_minutes=bad_mins, max_budget_usd=11.50,
                num_workers=8, regime="A_same_oracle_deterministic", amendment_id="S2-R1-PATH-D",
            )
    with pytest.raises(ValueError):
        validate_launch_limits(
            mode="preflight", max_allocation_minutes=11, max_budget_usd=11.50,
            num_workers=4, regime="A_same_oracle_deterministic", amendment_id="",
        )
    for bad_bud in (0.0, -1.0, float("nan"), float("inf"), 12.0, True):
        with pytest.raises(ValueError):
            validate_launch_limits(
                mode="path_d_pilot", max_allocation_minutes=114, max_budget_usd=bad_bud,
                num_workers=8, regime="A_same_oracle_deterministic", amendment_id="S2-R1-PATH-D",
            )
    with pytest.raises(ValueError):
        validate_launch_limits(
            mode="path_d_pilot", max_allocation_minutes=114, max_budget_usd=11.50,
            num_workers=4, regime="A_same_oracle_deterministic", amendment_id="S2-R1-PATH-D",
        )
    with pytest.raises(ValueError):
        validate_launch_limits(
            mode="path_d_pilot", max_allocation_minutes=114, max_budget_usd=11.50,
            num_workers=8, regime="B_deployment_normal", amendment_id="S2-R1-PATH-D",
        )

    # S2-R8 P0-1: Missing ledger MUST fail closed (NEVER implicitly create / reset cumulative spend to zero!)
    _AUTH_SHA = "a" * 64
    ledger_dir = tmp_path / "ledger_main"
    ledger = ledger_dir / "spend_ledger.json"
    with pytest.raises(RuntimeError, match="LEDGER MISSING"):
        reserve_path_d_spend_slot(
            ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_missing",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
        )
    bootstrap_spend_ledger(guard_root=ledger_dir, ledger_path=ledger)
    with pytest.raises(RuntimeError, match="LEDGER ALREADY EXISTS"):
        bootstrap_spend_ledger(guard_root=ledger_dir, ledger_path=ledger)

    # S2-R8 P0-2: Unrounded quote ceiling check ($4.73685/hr -> $9.000015 -> ceil $9.0001 > $9.00 MUST be rejected!)
    _, _, ceil_over9 = compute_authoritative_exposure_usd("path_d_pilot", 4.73685)
    assert ceil_over9 == 9.0001
    with pytest.raises(RuntimeError, match="single-run dollar ceiling"):
        reserve_path_d_spend_slot(
            ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_over9_exact",
            projected_max_usd=ceil_over9, effective_rate_usd_hr=4.73685, remaining_free_credit_usd=14.47,
            authority_code_sha256=_AUTH_SHA,
        )
    with pytest.raises(RuntimeError, match="single-run dollar ceiling"):
        reserve_path_d_spend_slot(
            ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_over9",
            projected_max_usd=9.05, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
        )
    import datetime as _dt_t1
    _t1_now = _dt_t1.datetime(2026, 11, 25, 10, 0, 0, tzinfo=_dt_t1.timezone.utc)
    reserve_path_d_spend_slot(
        ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_0001",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
        now_utc=_t1_now,
    )
    # Concurrent attempt 2 MUST be refused while attempt 1 is pending!
    with pytest.raises(RuntimeError, match="unresolved/active attempt"):
        reserve_path_d_spend_slot(
            ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_0002",
            projected_max_usd=1.0, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
            now_utc=_t1_now,
        )
    # Claim att_0001 and write durable terminal marker so recovery invariants are satisfied when settled!
    t_0001 = build_volume_admission_ticket(
        attempt_id="att_0001", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="t0001_" + "a" * 24,
        authority_code_sha256=_AUTH_SHA, now_utc=_t1_now,
    )
    (ledger_dir / "tickets").mkdir(parents=True, exist_ok=True)
    (ledger_dir / "tickets" / "att_0001.json").write_text(json.dumps(t_0001), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=ledger_dir, attempt_id="att_0001", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=t_0001["ticket_token"], ledger_path=ledger,
        expected_authority_code_sha256=_AUTH_SHA, now_epoch=_t1_now.timestamp(),
    )
    write_volume_terminal_marker(ledger_dir, "att_0001", {
        "attempt_id": "att_0001", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T10:00:00Z", "terminal_utc": "2026-11-25T10:10:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 600_000_000_000, "pre_commit_container_s": 600.0, "fatal_error": None,
        "modal_app_id": "ap-att_0001",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    # Ambiguous remote disconnect AND unverified_stop MUST BOTH keep subsequent launches BLOCKED until resolved!
    for blocking_st in ("ambiguous_remote_disconnect", "unverified_stop"):
        reconcile_path_d_spend_slot(
            ledger_path=ledger, attempt_id="att_0001", status=blocking_st, reconciled_cost_usd=8.9536
        )
        with pytest.raises(RuntimeError, match=blocking_st):
            reserve_path_d_spend_slot(
                ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_0002",
                projected_max_usd=1.0, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
                now_utc=_t1_now,
            )
    # Settling att_0001 after $8.9536 was recorded preserves monotonic $8.9536 charge (never drops to $6.00)!
    _t1_settle = _dt_t1.datetime(2026, 11, 25, 11, 1, 0, tzinfo=_dt_t1.timezone.utc)
    r_mono = reconcile_with_owner_terminal_evidence(
        guard_root=ledger_dir, ledger_path=ledger, attempt_id="att_0001",
        requested_status="completed_ok", observed_cost_usd="6.00",
        expected_authority_code_sha256=_AUTH_SHA,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=_make_verified_billing_evidence(ledger, "att_0001", cost_str="6.00", guard_root=ledger_dir),
        now_utc=_t1_settle,
    )
    assert r_mono["reconciled_cost_usd"] == 8.9536
    _t1_next = _dt_t1.datetime(2026, 11, 25, 11, 5, 0, tzinfo=_dt_t1.timezone.utc)
    with pytest.raises(RuntimeError, match="cumulative ceiling"):
        reserve_path_d_spend_slot(
            ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_0002",
            projected_max_usd=5.00, remaining_free_credit_usd=10.00, authority_code_sha256=_AUTH_SHA,
            now_utc=_t1_next,
        )
    with pytest.raises(RuntimeError, match="remaining_free_credit"):
        reserve_path_d_spend_slot(
            ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_0002",
            projected_max_usd=2.50, remaining_free_credit_usd=2.00, authority_code_sha256=_AUTH_SHA,
            now_utc=_t1_next,
        )
    with pytest.raises(RuntimeError, match="Duplicate single-use attempt_id"):
        reserve_path_d_spend_slot(
            ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_0001",
            mode="preflight", platform_timeout_s=600, projected_max_usd=1.0, remaining_free_credit_usd=5.51,
            authority_code_sha256=_AUTH_SHA, now_utc=_t1_next,
        )
    # Small follow-up within remaining cumulative ceiling ($8.9536 + $2.50 = $11.4536 <= $11.50) succeeds!
    reserve_path_d_spend_slot(
        ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_0003",
        mode="preflight", platform_timeout_s=600, projected_max_usd=2.50, remaining_free_credit_usd=5.51,
        authority_code_sha256=_AUTH_SHA, now_utc=_t1_next,
    )

    # S2-R8 P0-2: Billing validator MUST reject Metered=$15 / Credits=$0 / Billed=$15, zero credits, paid plan, and short cycle!
    import datetime as _dt
    valid_rates = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.04730", "mem_gib_hour_cost": "0.00800"}
    valid_sum = {
        "metered_cost": "15.65895839",
        "billed_cost": "0E-8",
        "adjustments": {"credits": "-15.60000000", "free_storage": "-0.04679355", "network_egress_allowance": "-0.01216485", "plan_cost": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.59611418", "deployed_apps": "0.00355779", "volumes": "0.04679355", "network_egress": "0.01216485"},
    }
    now_ok = _dt.datetime(2026, 11, 25, 22, 0, 0, tzinfo=_dt.timezone.utc)
    b_ok = parse_and_validate_modal_billing(valid_sum, valid_rates, platform_timeout_s=6840, now_utc=now_ok)
    assert b_ok["remaining_free_credit_est_usd"] == 14.4 and b_ok["billed_cost_usd"] == 0.0
    # Astra exact repro: Metered=$15, Credits=$0, Billed=$15 -> MUST fail closed!
    bad_billed = {
        "metered_cost": "15.00", "billed_cost": "15.00",
        "adjustments": {"credits": "0.00", "free_storage": "0.00", "network_egress_allowance": "0.00", "plan_cost": "0.00"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.00", "deployed_apps": "0.00"},
    }
    with pytest.raises(RuntimeError, match="nonzero Billed Cost"):
        parse_and_validate_modal_billing(bad_billed, valid_rates, platform_timeout_s=6840, now_utc=now_ok)
    # Zero applied credits even with $0 billed -> MUST fail closed!
    zero_cred = {
        "metered_cost": "0.00", "billed_cost": "0.00",
        "adjustments": {"credits": "0.00", "free_storage": "0.00", "network_egress_allowance": "0.00", "plan_cost": "0.00"},
        "metered_cost_breakdown": {"ephemeral_apps": "0.00", "deployed_apps": "0.00"},
    }
    with pytest.raises(RuntimeError, match="zero applied credits"):
        parse_and_validate_modal_billing(zero_cred, valid_rates, platform_timeout_s=6840, now_utc=now_ok)
    # Cycle ending in 30 minutes (< 6840 + 3600s) -> MUST fail closed!
    near_end = _dt.datetime(2026, 11, 30, 23, 30, 0, tzinfo=_dt.timezone.utc)
    with pytest.raises(RuntimeError, match="monthly billing cycle ends"):
        parse_and_validate_modal_billing(valid_sum, valid_rates, platform_timeout_s=6840, now_utc=near_end)
    # S2-R9 P0-2 exact Decimal boundary regressions:
    # (1) billed_cost="0.00000001" MUST fail closed!
    tiny_billed = json.loads(json.dumps(valid_sum))
    tiny_billed["billed_cost"] = "0.00000001"
    with pytest.raises(RuntimeError, match="nonzero Billed Cost"):
        parse_and_validate_modal_billing(tiny_billed, valid_rates, platform_timeout_s=6840, now_utc=now_ok)
    # (2) credits="-15.56000000" under-covering $15.59967197 compute MUST fail closed!
    short_cred = json.loads(json.dumps(valid_sum))
    short_cred["adjustments"]["credits"] = "-15.56000000"
    with pytest.raises(RuntimeError, match="lag metered compute"):
        parse_and_validate_modal_billing(short_cred, valid_rates, platform_timeout_s=6840, now_utc=now_ok)
    # (3) Full parser-to-admission path: H100=$3.97444211 -> all-in=$4.73684211 -> exact $9.000000009 -> ceil $9.0001 -> REJECTED!
    over_rates = {**valid_rates, "gpu_hour_cost_h100": "3.97444211"}
    b_over = parse_and_validate_modal_billing(valid_sum, over_rates, platform_timeout_s=6840, now_utc=now_ok)
    assert b_over["rates_usd_per_hr"]["container_all_in_exact"] == "4.73684211"
    _, eff_r_dec, exact_q_dec, ceil_q_dec = compute_authoritative_exposure_exact(
        "path_d_pilot", b_over["rates_usd_per_hr"]["container_all_in_exact"]
    )
    assert str(exact_q_dec) == "9.000000009" and str(ceil_q_dec) == "9.0001"
    with pytest.raises(RuntimeError, match="single-run dollar ceiling"):
        reserve_path_d_spend_slot(
            ledger_path=ledger, guard_root=ledger_dir, attempt_id="att_parser_over9",
            projected_max_usd=ceil_q_dec, effective_rate_usd_hr=eff_r_dec,
            remaining_free_credit_usd=b_over["remaining_free_credit_exact"],
            authority_code_sha256=_AUTH_SHA,
        )

    # Single-use shared-Volume admission ticket: refuses missing, wrong token, under-quoted exposure, AND replay!
    assert compute_authoritative_exposure_usd("path_d_pilot", 0.50) == (6840, AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR, 8.9536)
    ticket_only_guard = tmp_path / "vol_ticket_only"
    with pytest.raises(RuntimeError, match="single-use ticket missing"):
        claim_volume_admission_ticket(
            guard_root=ticket_only_guard, attempt_id="att_t1", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token="a" * 32,
            expected_authority_code_sha256=_AUTH_SHA,
        )
    # Under-quoted Path D ticket at preflight price MUST be rejected by claim_volume_admission_ticket!
    t_under = build_volume_admission_ticket(
        attempt_id="att_under", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=0.7854, ticket_token="secret_tok_" + "u" * 24,
        authority_code_sha256=_AUTH_SHA,
    )
    t_under_p = ticket_only_guard / "tickets" / "att_under.json"
    t_under_p.parent.mkdir(parents=True, exist_ok=True)
    t_under_p.write_text(json.dumps(t_under), encoding="utf-8")
    with pytest.raises(RuntimeError, match="outside authoritative range"):
        claim_volume_admission_ticket(
            guard_root=ticket_only_guard, attempt_id="att_under", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token=t_under["ticket_token"],
            expected_authority_code_sha256=_AUTH_SHA,
        )

    t_obj = build_volume_admission_ticket(
        attempt_id="att_t1", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="secret_tok_" + "a" * 24,
        authority_code_sha256=_AUTH_SHA,
    )
    t_path = ticket_only_guard / "tickets" / "att_t1.json"
    t_path.parent.mkdir(parents=True, exist_ok=True)
    t_path.write_text(json.dumps(t_obj), encoding="utf-8")
    with pytest.raises(RuntimeError, match="ticket_token cryptographic mismatch"):
        claim_volume_admission_ticket(
            guard_root=ticket_only_guard, attempt_id="att_t1", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token="wrong_tok__" + "b" * 24,
            expected_authority_code_sha256=_AUTH_SHA,
        )
    claimed = claim_volume_admission_ticket(
        guard_root=ticket_only_guard, attempt_id="att_t1", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=t_obj["ticket_token"],
        expected_authority_code_sha256=_AUTH_SHA,
    )
    assert claimed["attempt_id"] == "att_t1"
    # Second claim (replay) MUST fail closed via O_CREAT | O_EXCL!
    with pytest.raises(RuntimeError, match="ALREADY claimed"):
        claim_volume_admission_ticket(
            guard_root=ticket_only_guard, attempt_id="att_t1", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token=t_obj["ticket_token"],
            expected_authority_code_sha256=_AUTH_SHA,
        )

    # S2-R5 through S2-R8 P0-1 & P0-2:
    # (a) Releasing via aborted_before_dispatch MUST atomically revoke ticket & refuse delayed claim!
    guard_ev1 = tmp_path / "vol_ev1"
    ev_ledger = guard_ev1 / "ev_ledger.json"
    bootstrap_spend_ledger(guard_root=guard_ev1, ledger_path=ev_ledger)
    reserve_path_d_spend_slot(
        ledger_path=ev_ledger, guard_root=guard_ev1, attempt_id="att_abort",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
    )
    t_ab = build_volume_admission_ticket(
        attempt_id="att_abort", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="abort_tok_" + "z" * 24,
        authority_code_sha256=_AUTH_SHA,
    )
    (guard_ev1 / "tickets").mkdir(parents=True, exist_ok=True)
    (guard_ev1 / "tickets" / "att_abort.json").write_text(json.dumps(t_ab), encoding="utf-8")
    r_ab = reconcile_with_owner_terminal_evidence(
        guard_root=guard_ev1, ledger_path=ev_ledger, attempt_id="att_abort",
        requested_status="aborted_before_dispatch", observed_cost_usd=0.0,
        expected_authority_code_sha256=_AUTH_SHA,
        dispatch_confirmed_not_started=True,
    )
    assert r_ab["status"] == "aborted_before_dispatch"
    assert not (guard_ev1 / "tickets" / "att_abort.json").exists()
    with pytest.raises(RuntimeError, match="missing or revoked"):
        claim_volume_admission_ticket(
            guard_root=guard_ev1, attempt_id="att_abort", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token=t_ab["ticket_token"], ledger_path=ev_ledger,
            expected_authority_code_sha256=_AUTH_SHA,
        )

    # (b) Authority evidence-based release: missing marker, missing `teardown_error` key, OR bad types -> unverified_stop!
    reserve_path_d_spend_slot(
        ledger_path=ev_ledger, guard_root=guard_ev1, attempt_id="att_ev1",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
    )
    t_ev1 = build_volume_admission_ticket(
        attempt_id="att_ev1", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="ev1_token_" + "e" * 24,
        authority_code_sha256=_AUTH_SHA,
    )
    (guard_ev1 / "tickets" / "att_ev1.json").write_text(json.dumps(t_ev1), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=guard_ev1, attempt_id="att_ev1", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=t_ev1["ticket_token"], ledger_path=ev_ledger,
        expected_authority_code_sha256=_AUTH_SHA,
    )
    # Missing owner terminal marker -> authority forces unverified_stop & retains full $8.9536!
    r_miss = reconcile_with_owner_terminal_evidence(
        guard_root=guard_ev1, ledger_path=ev_ledger, attempt_id="att_ev1",
        requested_status="failed_verified_stopped", observed_cost_usd=0.50,
        expected_authority_code_sha256=_AUTH_SHA,
    )
    assert r_miss["status"] == "unverified_stop" and r_miss["reconciled_cost_usd"] == 8.9536
    # Missing mandatory `teardown_error` / v2 fields -> MUST STILL force unverified_stop!
    write_volume_terminal_marker(guard_ev1, "att_ev1", {
        "attempt_id": "att_ev1", "mode": "path_d_pilot", "owner_claimed": True, "terminal_utc": "2026-11-25T00:00:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_s": 100.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True,
        # intentionally OMIT `teardown_error`!
    })
    r_omit = reconcile_with_owner_terminal_evidence(
        guard_root=guard_ev1, ledger_path=ev_ledger, attempt_id="att_ev1",
        requested_status="completed_ok", observed_cost_usd=0.20,
        expected_authority_code_sha256=_AUTH_SHA,
    )
    assert r_omit["status"] == "unverified_stop" and r_omit["reconciled_cost_usd"] == 8.9536
    # S2-R7 P0-1: Object-valued mode, list-valued terminal_utc, ok=True with non-null fatal_error,
    # ok=True with driver_timed_out=True, and ok=True with final_summary_present=False ALL force unverified_stop!
    for bad_fields in (
        {"mode": {"nested": "bad"}},
        {"terminal_utc": ["2026-11-25T00:00:00Z"]},
        {"fatal_error": "unexpected_crash"},
        {"driver_timed_out": True},
        {"final_summary_present": False},
        {"driver_pg_verified_dead": False, "ok": False, "driver_rc": -9, "fatal_error": "pg_alive"},
    ):
        marker_bad = {
            "attempt_id": "att_ev1", "mode": "path_d_pilot", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T00:00:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_s": 120.0, "fatal_error": None,
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
            **bad_fields,
        }
        write_volume_terminal_marker(guard_ev1, "att_ev1", marker_bad)
        r_bad = reconcile_with_owner_terminal_evidence(
            guard_root=guard_ev1, ledger_path=ev_ledger, attempt_id="att_ev1",
            requested_status="completed_ok", observed_cost_usd=0.20,
            expected_authority_code_sha256=_AUTH_SHA,
        )
        assert r_bad["status"] == "unverified_stop" and r_bad["reconciled_cost_usd"] == 8.9536, bad_fields

    # (c) S2-R7/S2-R9 P0-1: Unclaimed reservation MUST NEVER settle at $0.0013 (without marker -> unverified_stop
    #     at $8.9536; with rogue terminal marker on unclaimed reserved row -> LEDGER CORRUPT)!
    guard_ev2 = tmp_path / "vol_ev2"
    ev_ledger2 = guard_ev2 / "ev_ledger2.json"
    bootstrap_spend_ledger(guard_root=guard_ev2, ledger_path=ev_ledger2)
    reserve_path_d_spend_slot(
        ledger_path=ev_ledger2, guard_root=guard_ev2, attempt_id="att_ev2",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
    )
    r_unclaimed = reconcile_with_owner_terminal_evidence(
        guard_root=guard_ev2, ledger_path=ev_ledger2, attempt_id="att_ev2",
        requested_status="completed_ok", observed_cost_usd=0.0013,
        expected_authority_code_sha256=_AUTH_SHA,
    )
    assert r_unclaimed["status"] == "unverified_stop" and r_unclaimed["reconciled_cost_usd"] == 8.9536

    guard_ev2b = tmp_path / "vol_ev2b"
    ev_ledger2b = guard_ev2b / "ev_ledger2b.json"
    bootstrap_spend_ledger(guard_root=guard_ev2b, ledger_path=ev_ledger2b)
    reserve_path_d_spend_slot(
        ledger_path=ev_ledger2b, guard_root=guard_ev2b, attempt_id="att_ev2b",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
    )
    write_volume_terminal_marker(guard_ev2b, "att_ev2b", {
        "attempt_id": "att_ev2b", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T00:00:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_s": 1.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reconcile_with_owner_terminal_evidence(
            guard_root=guard_ev2b, ledger_path=ev_ledger2b, attempt_id="att_ev2b",
            requested_status="completed_ok", observed_cost_usd=0.0013,
            expected_authority_code_sha256=_AUTH_SHA,
        )

    # (d) Properly claimed attempt with clean v2 6400s marker & observed_cost_usd=0.0:
    #     records owner-duration-floored `estimated_run_cost_usd` separately from conservative `reconciled_cost_usd`
    #     (retaining full $8.9536 reservation against cumulative cap without releasing unverified headroom)!
    guard_ev3 = tmp_path / "vol_ev3"
    ev_ledger3 = guard_ev3 / "ev_ledger3.json"
    bootstrap_spend_ledger(guard_root=guard_ev3, ledger_path=ev_ledger3)
    reserve_path_d_spend_slot(
        ledger_path=ev_ledger3, guard_root=guard_ev3, attempt_id="att_ev3",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
    )
    t_ev3 = build_volume_admission_ticket(
        attempt_id="att_ev3", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="ev3_token_" + "f" * 24,
        authority_code_sha256=_AUTH_SHA,
    )
    (guard_ev3 / "tickets").mkdir(parents=True, exist_ok=True)
    (guard_ev3 / "tickets" / "att_ev3.json").write_text(json.dumps(t_ev3), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=guard_ev3, attempt_id="att_ev3", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=t_ev3["ticket_token"], ledger_path=ev_ledger3,
        expected_authority_code_sha256=_AUTH_SHA,
    )
    write_volume_terminal_marker(guard_ev3, "att_ev3", {
        "attempt_id": "att_ev3", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T00:00:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 6_400_000_000_000, "pre_commit_container_s": 6400.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    r_ok = reconcile_with_owner_terminal_evidence(
        guard_root=guard_ev3, ledger_path=ev_ledger3, attempt_id="att_ev3",
        requested_status="completed_ok", observed_cost_usd=0.0,
        expected_authority_code_sha256=_AUTH_SHA,
    )
    import math as _math
    expected_floor = _math.ceil(((6400.0 / 3600.0) * AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR) * 10000.0 - 1e-12) / 10000.0
    assert r_ok["status"] == "completed_ok"
    assert r_ok["estimated_run_cost_usd"] == expected_floor
    assert r_ok["reconciled_cost_usd"] == 8.9536
    assert r_ok["invoice_verified"] is False
    # Replaying finalized attempt at lower cost MUST fail closed!
    with pytest.raises(RuntimeError, match="already finalized"):
        reconcile_with_owner_terminal_evidence(
            guard_root=guard_ev3, ledger_path=ev_ledger3, attempt_id="att_ev3",
            requested_status="completed_ok", observed_cost_usd=0.0,
            expected_authority_code_sha256=_AUTH_SHA,
        )
    # S2-R8 P0-1: Deleting the ledger while prior claim/terminal artifacts exist MUST fail BOTH reserve AND re-bootstrap!
    ev_ledger3.unlink()
    with pytest.raises(RuntimeError, match="LEDGER MISSING"):
        reserve_path_d_spend_slot(
            ledger_path=ev_ledger3, guard_root=guard_ev3, attempt_id="att_after_loss",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
        )
    with pytest.raises(RuntimeError, match="LEDGER BOOTSTRAP REFUSED"):
        bootstrap_spend_ledger(guard_root=guard_ev3, ledger_path=ev_ledger3)

    # (e) S2-R7 P0-2 & S2-R8 P0-1: Corrupted ledgers (bad schema, missing `attempts`, unknown status, NaN/neg cost,
    #     or `completed_ok` row lacking claim/terminal provenance) MUST ALL fail closed!
    _HDR = '"version":"gateaudit_spend_ledger_v2","bootstrapped_utc":"2026-11-25T00:00:00Z","cumulative_ceiling_usd":11.5,'
    for idx_corrupt, raw_bad in enumerate((
        '{"version":"broken_no_attempts"}',
        '{' + _HDR + '"attempts":{"a1":{"mode":"path_d_pilot","status":"mystery_status","projected_max_usd":8.9536,"reconciled_cost_usd":1.0,"invoice_verified":false,"authority_code_sha256":"' + _AUTH_SHA + '"}}}',
        '{' + _HDR + '"attempts":{"a1":{"mode":"path_d_pilot","status":"completed_ok","projected_max_usd":8.9536,"reconciled_cost_usd":NaN,"invoice_verified":false,"authority_code_sha256":"' + _AUTH_SHA + '"}}}',
        '{' + _HDR + '"attempts":{"a1":{"mode":"path_d_pilot","status":"completed_ok","projected_max_usd":8.9536,"reconciled_cost_usd":-5.0,"invoice_verified":false,"authority_code_sha256":"' + _AUTH_SHA + '"}}}',
        '{' + _HDR + '"attempts":{"a1":{"mode":"invalid_mode","status":"completed_ok","projected_max_usd":8.9536,"reconciled_cost_usd":1.0,"invoice_verified":false,"authority_code_sha256":"' + _AUTH_SHA + '"}}}',
        '{' + _HDR + '"attempts":{"a1":{"mode":"path_d_pilot","status":"completed_ok","projected_max_usd":8.9536,"reconciled_cost_usd":8.9536,"invoice_verified":false,"authority_code_sha256":"' + _AUTH_SHA + '"}}}',
    )):
        bad_dir = tmp_path / f"corrupt_dir_{idx_corrupt}"
        bad_dir.mkdir(parents=True, exist_ok=True)
        bad_l = bad_dir / "ledger.json"
        bad_l.write_text(raw_bad, encoding="utf-8")
        with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
            reserve_path_d_spend_slot(
                ledger_path=bad_l, guard_root=bad_dir, attempt_id="att_after_corrupt",
                projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
            )

    # (f) S2-R9 P0-1 recovery counterexamples:
    #     1) `aborted_before_dispatch` row with `reconciled_cost_usd=0`, `claimed_utc`, AND claim+terminal artifacts -> LEDGER CORRUPT!
    ab_dir = tmp_path / "corrupt_aborted_claimed"
    (ab_dir / "claimed").mkdir(parents=True)
    (ab_dir / "claimed" / "a_ab.claim.json").write_text(
        json.dumps({"attempt_id": "a_ab", "mode": "path_d_pilot", "claimed_utc": "2026-11-25T00:00:00Z", "authority_code_sha256": _AUTH_SHA}), encoding="utf-8"
    )
    write_volume_terminal_marker(ab_dir, "a_ab", {
        "attempt_id": "a_ab", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T00:01:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_s": 1.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    ab_l = ab_dir / "ledger.json"
    ab_l.write_text(json.dumps({
        "version": "gateaudit_spend_ledger_v2",
        "bootstrapped_utc": "2026-11-25T00:00:00Z",
        "cumulative_ceiling_usd": 11.50,
        "attempts": {
            "a_ab": {
                "attempt_id": "a_ab", "mode": "path_d_pilot", "status": "aborted_before_dispatch",
                "claimed_utc": "2026-11-25T00:00:00Z", "reconciled_utc": "2026-11-25T00:01:00Z",
                "projected_max_usd": 8.9536, "reconciled_cost_usd": 0.0,
                "invoice_verified": False, "authority_code_sha256": _AUTH_SHA,
            }
        },
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reserve_path_d_spend_slot(
            ledger_path=ab_l, guard_root=ab_dir, attempt_id="att_after_ab_corrupt",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
        )
    #     2) `completed_ok` row asserting unattested `invoice_verified=True` with $0.0014 on 1-sec marker -> LEDGER CORRUPT!
    inv_dir = tmp_path / "corrupt_invoice_flag"
    (inv_dir / "claimed").mkdir(parents=True)
    (inv_dir / "claimed" / "a_inv.claim.json").write_text(
        json.dumps({"attempt_id": "a_inv", "mode": "path_d_pilot", "claimed_utc": "2026-11-25T00:00:00Z", "authority_code_sha256": _AUTH_SHA}), encoding="utf-8"
    )
    write_volume_terminal_marker(inv_dir, "a_inv", {
        "attempt_id": "a_inv", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T00:01:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_s": 1.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    inv_l = inv_dir / "ledger.json"
    inv_l.write_text(json.dumps({
        "version": "gateaudit_spend_ledger_v2",
        "bootstrapped_utc": "2026-11-25T00:00:00Z",
        "cumulative_ceiling_usd": 11.50,
        "attempts": {
            "a_inv": {
                "attempt_id": "a_inv", "mode": "path_d_pilot", "status": "completed_ok",
                "claimed_utc": "2026-11-25T00:00:00Z", "reconciled_utc": "2026-11-25T00:01:00Z",
                "projected_max_usd": 8.9536, "reconciled_cost_usd": 0.0014, "invoice_verified": True,
                "authority_code_sha256": _AUTH_SHA,
            }
        },
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reserve_path_d_spend_slot(
            ledger_path=inv_l, guard_root=inv_dir, attempt_id="att_after_inv_corrupt",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_AUTH_SHA,
        )

    # S2-R5 P0-1: Simultaneous concurrent reservation race from 2 independent OS processes -> EXACTLY 1 succeeds!
    import subprocess
    race_dir = tmp_path / "race_dir"
    race_ledger = race_dir / "race_ledger.json"
    bootstrap_spend_ledger(guard_root=race_dir, ledger_path=race_ledger)
    race_code = (
        f"import pathlib, sys; sys.path.insert(0, {str(_REPO_ROOT)!r}); "
        "from gateaudit.spend_guard import reserve_path_d_spend_slot; "
        f"reserve_path_d_spend_slot(ledger_path=pathlib.Path({str(race_ledger)!r}), "
        f"guard_root=pathlib.Path({str(race_dir)!r}), "
        f"attempt_id=sys.argv[1], projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256={_AUTH_SHA!r})"
    )
    p1 = subprocess.Popen([sys.executable, "-c", race_code, "race_att_1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p2 = subprocess.Popen([sys.executable, "-c", race_code, "race_att_2"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rc1, rc2 = p1.wait(timeout=15), p2.wait(timeout=15)
    assert sorted([rc1 == 0, rc2 == 0]) == [False, True]


def test_canonical_appworld_db_digest_v3_autoincrement_sqliteX_nul_and_manifest_faults() -> None:
    # P0-4 (S2-R3): Canonical v3 SQLite digest separates AUTOINCREMENT sequence state, hashes user table `sqliteX`,
    # separates NUL bytes, is row-order-invariant, rejects open transactions, and requires all 12 official apps!
    assert APPWORLD_DB_STATE_DIGEST_VERSION == "appworld_db_state_v3"

    def _make_conn(rows: List[Tuple[int, str]]) -> sqlite3.Connection:
        c = sqlite3.connect(":memory:")
        c.execute("CREATE TABLE notes (id INTEGER, body TEXT)")
        c.executemany("INSERT INTO notes VALUES (?, ?)", rows)
        c.commit()
        return c

    # 1. Exact S2-R3 AUTOINCREMENT divergence repro: identical user rows, different sqlite_sequence -> DIFFERENT hash!
    c_ai1 = sqlite3.connect(":memory:")
    c_ai1.execute("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, v TEXT)")
    c_ai1.execute("INSERT INTO items (v) VALUES ('keep')")
    c_ai1.commit()
    c_ai2 = sqlite3.connect(":memory:")
    c_ai2.execute("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, v TEXT)")
    c_ai2.execute("INSERT INTO items (v) VALUES ('keep')")
    c_ai2.execute("INSERT INTO items (v) VALUES ('temp')")
    c_ai2.execute("DELETE FROM items WHERE v='temp'")
    c_ai2.commit()
    assert c_ai1.execute("SELECT * FROM items").fetchall() == c_ai2.execute("SELECT * FROM items").fetchall()
    assert compute_sqlite_connection_canonical_hash(c_ai1) != compute_sqlite_connection_canonical_hash(c_ai2)

    # 2. Properly escaped `sqlite\_%`: legal user table named `sqliteX` MUST be hashed!
    c_sx1 = sqlite3.connect(":memory:")
    c_sx1.execute("CREATE TABLE sqliteX (k TEXT)")
    c_sx1.execute("INSERT INTO sqliteX VALUES ('A')")
    c_sx1.commit()
    c_sx2 = sqlite3.connect(":memory:")
    c_sx2.execute("CREATE TABLE sqliteX (k TEXT)")
    c_sx2.execute("INSERT INTO sqliteX VALUES ('B')")
    c_sx2.commit()
    assert compute_sqlite_connection_canonical_hash(c_sx1) != compute_sqlite_connection_canonical_hash(c_sx2)

    # 2b. S2-R7 P0-4 exact TEMP-table shadowing repro: same-named TEMP table MUST NOT shadow main.items!
    c_sh1 = sqlite3.connect(":memory:")
    c_sh1.execute("CREATE TABLE items (v INT)")
    c_sh1.execute("INSERT INTO items VALUES (1)")
    c_sh1.execute("CREATE TEMP TABLE items (v INT)")
    c_sh1.execute("INSERT INTO temp.items VALUES (999)")
    c_sh1.commit()
    c_sh2 = sqlite3.connect(":memory:")
    c_sh2.execute("CREATE TABLE items (v INT)")
    c_sh2.execute("INSERT INTO items VALUES (2)")
    c_sh2.execute("CREATE TEMP TABLE items (v INT)")
    c_sh2.execute("INSERT INTO temp.items VALUES (999)")
    c_sh2.commit()
    assert compute_sqlite_connection_canonical_hash(c_sh1) != compute_sqlite_connection_canonical_hash(c_sh2)

    # 3. NUL-byte separation: "X\0left" vs "X\0right" MUST produce DIFFERENT hashes!
    c1 = _make_conn([(1, "X\x00left")])
    c2 = _make_conn([(1, "X\x00right")])
    assert compute_sqlite_connection_canonical_hash(c1) != compute_sqlite_connection_canonical_hash(c2)

    # 4. Row scan order invariance: same rows inserted in opposite order MUST produce IDENTICAL hashes!
    ca = _make_conn([(1, "alpha"), (2, "beta")])
    cb = _make_conn([(2, "beta"), (1, "alpha")])
    assert compute_sqlite_connection_canonical_hash(ca) == compute_sqlite_connection_canonical_hash(cb)

    # 5. Uncommitted open transaction MUST fail closed!
    cu = _make_conn([(1, "committed")])
    cu.execute("INSERT INTO notes VALUES (2, 'uncommitted')")
    assert cu.in_transaction is True
    with pytest.raises(RuntimeError, match="uncommitted open transaction"):
        compute_sqlite_connection_canonical_hash(cu)
    cu.rollback()

    # 6. Full 12-app fake AppWorld world returns v3 and separates NUL-byte mutations cleanly
    class _RawWrap:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.driver_connection = conn
        def close(self) -> None:
            return

    class _Eng:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self._conn = conn
        def raw_connection(self) -> _RawWrap:
            return _RawWrap(self._conn)

    def _build_world(app_conns: Dict[str, sqlite3.Connection], req_apps: Tuple[str, ...]) -> Tuple[Any, Any]:
        w = types.SimpleNamespace(
            output_db_home_path_in_memory=":memory:test",
            models={k: object() for k in app_conns},
            requester=types.SimpleNamespace(apps=req_apps),
        )
        ml = types.SimpleNamespace(
            db_home_to_app_path=lambda home, app: f"{home}:{app}",
            get_db_engine=lambda p: _Eng(app_conns[p.split(":")[-1]]),
        )
        return w, ml

    all_apps = tuple(sorted(OFFICIAL_APPWORLD_APPS))
    conns_left = {a: (_make_conn([(1, "X\x00left")]) if a == "simple_note" else _make_conn([])) for a in all_apps}
    conns_right = {a: (_make_conn([(1, "X\x00right")]) if a == "simple_note" else _make_conn([])) for a in all_apps}
    wl, mll = _build_world(conns_left, all_apps)
    wr, mlr = _build_world(conns_right, all_apps)
    dl, kl = compute_appworld_db_state_digest_with_kind(wl, "t1", ["SAME_OUT"], 0, model_lib_mod=mll)
    dr, kr = compute_appworld_db_state_digest_with_kind(wr, "t1", ["SAME_OUT"], 0, model_lib_mod=mlr)
    assert kl == APPWORLD_DB_STATE_DIGEST_VERSION and kr == APPWORLD_DB_STATE_DIGEST_VERSION
    assert dl != dr

    # 7. 1-app stand-in MUST fail closed (NOT emit appworld_db_state_v3!)
    w1, ml1 = _build_world({"simple_note": conns_left["simple_note"]}, ("simple_note",))
    _d1, k1 = compute_appworld_db_state_digest_with_kind(w1, "t1", ["SAME_OUT"], 0, model_lib_mod=ml1)
    assert k1 == APPWORLD_TRANSCRIPT_DIGEST_VERSION

    for cc in list(conns_left.values()) + list(conns_right.values()) + [c_ai1, c_ai2, c_sx1, c_sx2, c_sh1, c_sh2, c1, c2, ca, cb, cu]:
        cc.close()


def test_strict_flush_schema_finish_reason_and_missing_meta() -> None:
    tok = MockTestTokenizer()
    # Missing raw output_ids -> fail closed
    with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), omit_output_ids=True) as srv:
        with pytest.raises(ValueError, match="omitted raw output_ids"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
    # Missing cached_tokens -> fail closed (NEVER silently zero!)
    with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), omit_meta_keys=("cached_tokens",)) as srv:
        with pytest.raises(ValueError, match="omitted required cached_tokens"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
    # Missing completion_tokens -> fail closed
    with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), omit_meta_keys=("completion_tokens",)) as srv:
        with pytest.raises(ValueError, match="omitted required completion_tokens"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
    # Inadmissible finish_reason="abort" -> fail closed (NEVER agent_done!)
    with _LocalMockSGLangServer(lambda _i, _s: ("", 0), finish_reason_type="abort") as srv:
        with pytest.raises(RuntimeError, match="inadmissible finish_reason='abort'"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
    # S2-R8 P0-3: Inflated prompt_tokens/cached_tokens, out-of-vocab output_ids, AND duplicate JSON keys on /generate
    # MUST ALL fail closed at BOTH wire AND cohort boundaries!
    with _LocalMockSGLangServer(
        lambda _i, _s: ("ok", 0), override_prompt_tokens=1000000, override_cached_tokens=999999
    ) as srv:
        with pytest.raises(ValueError, match="submitted len\\(input_ids\\)"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
            tasks_1 = make_synthetic_appworld_split("dev")[:1]
            with pytest.raises(ValueError, match="submitted len\\(input_ids\\)"):
                run_parallel_independent_cohort(
                    pool=pool, tasks=tasks_1, harnesses=make_default_full_harnesses(max_steps=2),
                    tokenizer=tok, llm=SGLangHTTPClient(srv.base_url, tokenizer=tok),
                )
    with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), override_output_ids=[4294967295]) as srv:
        with pytest.raises(ValueError, match="out of vocabulary bounds"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
    dup_gen_json = (
        '{"text":"ok","output_ids":[111,107],"meta_info":'
        '{"prompt_tokens":2,"completion_tokens":2,"cached_tokens":0,'
        '"finish_reason":{"type":"abort","type":"stop"}}}'
    )
    with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), raw_generate_body=dup_gen_json) as srv:
        with pytest.raises(RuntimeError, match="duplicate JSON key 'type'"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
    # S2-R8 P1: Request cancelled during generation MUST still record a dispatched interval in telemetry!
    ev_c = threading.Event()
    def _cancel_mid_policy(_i: Tuple[int, ...], _s: Dict[str, Any]) -> Tuple[str, int]:
        ev_c.set()
        return "ok", 0
    with _LocalMockSGLangServer(_cancel_mid_policy) as srv:
        cli_c = SGLangHTTPClient(srv.base_url, tokenizer=tok, record_request_intervals=True)
        with pytest.raises(RuntimeError, match="cancelled during generation"):
            cli_c.generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42, cancel_event=ev_c)
        ivs_c = cli_c.pop_request_intervals()
        assert len(ivs_c) == 1 and ivs_c[0].finish_reason == "cancelled_after_dispatch"
    # S2-R8 P1: Protected loader MUST revalidate Phase2ReleaseAuthorization dataclass integrity (not duck-typed attributes)!
    fake_auth = types.SimpleNamespace(approved_split="test_normal", phase1_dev_gate_passed=True)
    with pytest.raises(ProtectedSplitComplianceError):
        load_real_appworld_tasks(pathlib.Path("/tmp"), split="test_normal", phase2_auth=fake_auth)  # type: ignore[arg-type]
    # S2-R9 P0-3: Path D pinned tokenizer loader MUST use config.json["vocab_size"] (NOT smaller len(tokenizer))!
    import tempfile
    with tempfile.TemporaryDirectory() as td_tok:
        mdir = pathlib.Path(td_tok)
        (mdir / "config.json").write_text(json.dumps({"vocab_size": 151936}), encoding="utf-8")
        class _SmallHF:
            chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
            vocab_size = 100
            def __len__(self) -> int:
                return 100
            def apply_chat_template(self, msgs: Any, tokenize: bool = False, **kw: Any) -> Any:
                return [1, 2] if tokenize else "ok"
        pinned_tok = load_pinned_qwen3_tokenizer(mdir, hf_tokenizer_loader=lambda _p: _SmallHF())
        assert pinned_tok.vocab_size == 151936
        # Token ID 150000 (model-valid, > tokenizer len=100) MUST succeed; 151936 MUST fail!
        with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), override_output_ids=[150000]) as srv_ok_v:
            r_v = SGLangHTTPClient(srv_ok_v.base_url, tokenizer=pinned_tok).generate_from_token_ids((1, 2), "ok", 32, 0.0, 1.0, 42)
            assert r_v.completion_token_ids == (150000,)
        with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), override_output_ids=[151936]) as srv_bad_v:
            with pytest.raises(ValueError, match="out of vocabulary bounds"):
                SGLangHTTPClient(srv_bad_v.base_url, tokenizer=pinned_tok).generate_from_token_ids((1, 2), "ok", 32, 0.0, 1.0, 42)
    # S2-R9 P1: Protected loader errors (e.g. missing data dir / Task.load failures) MUST be uniformly redacted!
    from gateaudit.runner import Phase2ReleaseAuthorization
    valid_prot_auth = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="a" * 64,
        harness_roster_sha256="b" * 64,
        selector_model_sha256="c" * 64,
    )
    with pytest.raises(RuntimeError, match="Protected split task loading failed \\(details redacted\\)"):
        load_real_appworld_tasks(pathlib.Path("/nonexistent/secret_test_path"), split="test_normal", phase2_auth=valid_prot_auth)
    # Flush allowlist-only checks (S2-R3 P0-7 & S2-R4 P0-5): reject contradictory nested dict & extra keys!
    for bad_flush in (
        {"success": False},
        False,
        {"status": "failed"},
        {},
        {"unknown": 1},
        {"ok": True, "result": {"flushed": False}},
        {"ok": True, "extra": 1},
        '{"ok":false,"ok":true}',
        "something bad",
    ):
        with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), flush_payload=bad_flush) as srv:
            with pytest.raises(RuntimeError, match="SGLang /flush_cache failed"):
                SGLangHTTPClient(srv.base_url, tokenizer=tok).flush_cache(strict=True)
    # Empty HTTP 202 MUST fail strict HTTP 200 contract on /flush_cache!
    with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), flush_payload="", flush_status_code=202) as srv:
        with pytest.raises(RuntimeError, match="expected exact HTTP 200"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).flush_cache(strict=True)
    # S2-R7 P0-5: HTTP 302 -> /health (both direct AND on 3rd flush of sentinel!) MUST fail closed!
    for rc_redir in (301, 302, 307, 308):
        with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), flush_redirect_seq=[(rc_redir, "/health")]) as srv:
            with pytest.raises(RuntimeError, match="disallowed HTTP redirect"):
                SGLangHTTPClient(srv.base_url, tokenizer=tok).flush_cache(strict=True)
    with _LocalMockSGLangServer(
        lambda _i, _s: ("READY", 0),
        flush_redirect_seq=[None, None, (302, "/health")],
    ) as srv:
        with pytest.raises(RuntimeError, match="disallowed HTTP redirect"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).verify_flush_with_sentinel(tok)
    # Documented SGLang empty body, "Cache flushed.\n", AND live SGLang 0.5.10.post1 two-line text MUST succeed on HTTP 200!
    sglang_0510_live_flush_body = (
        "Cache flushed.\n"
        "Please check backend logs for more details. "
        "(When there are running or waiting requests, the operation will not be performed.)\n"
    )
    for ok_flush in ("", "Cache flushed.\n", sglang_0510_live_flush_body, {"flushed": True}, {"status": "ok"}, True):
        with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), flush_payload=ok_flush) as srv:
            assert SGLangHTTPClient(srv.base_url, tokenizer=tok).flush_cache(strict=True) is True
    # Live SGLang 0.5.10.post1 text MUST pass sentinel eviction verification AND still fail closed if eviction is broken!
    with _LocalMockSGLangServer(lambda _i, _s: ("READY", 0), flush_payload=sglang_0510_live_flush_body) as srv:
        proof_live_txt = SGLangHTTPClient(srv.base_url, tokenizer=tok).verify_flush_with_sentinel(tok)
        assert proof_live_txt["verified_eviction"] is True
    with _LocalMockSGLangServer(
        lambda _i, _s: ("READY", 0), flush_payload=sglang_0510_live_flush_body, broken_flush_eviction=True
    ) as srv:
        with pytest.raises(RuntimeError, match="Verified flush sentinel FAILED"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).verify_flush_with_sentinel(tok)
    # Non-matching multiline/suffix text MUST still fail closed!
    for bad_multiline in (
        "Cache flushed.\nUnexpected extra note.\n",
        "Cache NOT flushed.\nPlease check backend logs for more details. (When there are running or waiting requests, the operation will not be performed.)\n",
        sglang_0510_live_flush_body + "Extra trailing text.",
    ):
        with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0), flush_payload=bad_multiline) as srv:
            with pytest.raises(RuntimeError, match="SGLang /flush_cache failed"):
                SGLangHTTPClient(srv.base_url, tokenizer=tok).flush_cache(strict=True)
    # Sentinel MUST fail closed if first 2 flushes succeed and ONLY the 3rd (final) flush returns a contradictory/failed payload!
    for bad_final in ({"status": "failed"}, False, {"ok": True, "result": {"flushed": False}}):
        with _LocalMockSGLangServer(
            lambda _i, _s: ("READY", 0),
            flush_payload_seq=[{"flushed": True}, {"flushed": True}, bad_final],
        ) as srv:
            with pytest.raises(RuntimeError, match="SGLang /flush_cache failed"):
                SGLangHTTPClient(srv.base_url, tokenizer=tok).verify_flush_with_sentinel(tok)
    # Non-evicting flush detected by sentinel!
    with _LocalMockSGLangServer(lambda _i, _s: ("READY", 0), broken_flush_eviction=True) as srv:
        with pytest.raises(RuntimeError, match="Verified flush sentinel FAILED"):
            SGLangHTTPClient(srv.base_url, tokenizer=tok).verify_flush_with_sentinel(tok)


def test_stage_b_isolation_probe_rejects_constant_hasher_and_forced_respawn() -> None:
    # P0-3: Constant DB digest and forced respawn MUST BOTH fail Stage B!
    tasks = make_synthetic_appworld_split("dev")[:1]
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
        # Happy path passes with identical controlled transcripts & same slot-0 PID
        iso = run_checked_isolation_and_reset_probe(pool, tasks[0].task_id, backend="local_sqlite")
        assert iso["all_passed"] is True
        assert iso["controlled_outputs"]["a"] == iso["controlled_outputs"]["b"] == "ISO_STEP1_OK"
        assert iso["slot0_reset_mechanism"] == "reused_same_pid"

        # Fault 1: constant DB hasher (all digests identical) MUST FAIL even though Worker A mutated!
        orig_run = pool.run_interactive_session
        def _const_digest_run(*args: Any, **kwargs: Any) -> Any:
            ev = orig_run(*args, **kwargs)
            return dataclass_replace(ev, digest="0" * 64)
        pool.run_interactive_session = _const_digest_run  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="db_digest_detected_mutation_under_identical_transcript"):
                run_checked_isolation_and_reset_probe(pool, tasks[0].task_id, backend="local_sqlite")
        finally:
            pool.run_interactive_session = orig_run  # type: ignore[method-assign]

        # Fault 2: forced respawn on slot-0 reset (changed PID) MUST FAIL when require_same_slot0_pid=True!
        def _respawn_pid_run(*args: Any, **kwargs: Any) -> Any:
            ev = orig_run(*args, **kwargs)
            if "iso_probe_reset_" in str(kwargs.get("experiment_name", "")):
                return dataclass_replace(ev, worker_pid=(ev.worker_pid or 1) + 99999)
            return ev
        pool.run_interactive_session = _respawn_pid_run  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="slot0_reset_pid_contract"):
                run_checked_isolation_and_reset_probe(
                    pool, tasks[0].task_id, backend="local_sqlite", require_same_slot0_pid=True
                )
        finally:
            pool.run_interactive_session = orig_run  # type: ignore[method-assign]


def test_parallel_fork_c3_summarizer_binding_replay_error_and_fail_fast() -> None:
    # P0-5: Exercise (1) C3 compaction with canonical Python+DB state, (2) recoverable step error (`last_ok=False`)
    # in shared prefix verifying replay_completed counts ONLY successful steps, AND (3) fail-fast abort!
    tok = MockTestTokenizer()

    def _make_policy(inject_step1_error: bool) -> Callable[[Tuple[int, ...], Dict[str, Any]], Tuple[str, int]]:
        def _policy(in_ids: Tuple[int, ...], sp: Dict[str, Any]) -> Tuple[str, int]:
            rendered = bytes(in_ids).decode("utf-8", errors="ignore")
            if "Produce a concise factual working-memory summary" in rendered:
                return "SUMMARY: compacted cleanly.", 0
            n_tools = rendered.count("<tool_response>")
            if "[MASKED_TOOL_OUTPUT" in rendered:
                return "<think>masked</think>\n```python\napi_set('branch', 'masked')\nprint('M')\n```", 0
            if inject_step1_error and n_tools == 0:
                return "<think>err step</think>\n```python\n1 / 0\n```", 0
            if n_tools < 6:
                return f"<think>step {n_tools+1}</think>\n```python\napi_set('s', '{n_tools+1}')\nprint('ok', {n_tools+1}, 'Z' * 40)\n```", 0
            return "<think>done</think>\nTASK_COMPLETE", 0
        return _policy

    tasks = make_synthetic_appworld_split("dev")[:2]
    base_h = make_default_full_harnesses(max_steps=8)
    harnesses = tuple(
        dataclass_replace(h, compaction_trigger_tokens=120, compaction_keep_recent=2)
        if h.strategy == "working_memory"
        else h
        for h in base_h
    )
    # 1. Clean C3 compaction + parallel fork with strict full state digest!
    with _LocalMockSGLangServer(_make_policy(False)) as srv:
        cli = SGLangHTTPClient(srv.base_url, tokenizer=tok)
        with IsolatedAppWorldPool(num_workers=4, backend="local_sqlite") as pool:
            cli.flush_cache(strict=True)
            im = run_parallel_independent_cohort(
                pool=pool, tasks=tasks, harnesses=harnesses, tokenizer=tok, llm=cli,
                expected_digest_kind=LOCAL_STATE_DIGEST_VERSION,
            )
            cli.flush_cache(strict=True)
            fm = run_parallel_forked_cohort(
                pool=pool, tasks=tasks, harnesses=harnesses, tokenizer=tok, llm=cli,
                expected_digest_kind=LOCAL_STATE_DIGEST_VERSION,
            )
            assert fm.total_summarizer_calls >= 2
            assert fm.total_summarizer_prompt_tokens > 0
            assert any(r.request_kind == "summarizer" for r in fm.request_intervals)
            assert len(fm.request_intervals) == fm.total_main_calls + fm.total_summarizer_calls
            for td in tasks:
                rep = verify_fork_equivalence(
                    im.summaries_by_task_id[td.task_id],
                    fm.summaries_by_task_id[td.task_id],
                    require_full_state_digest=True,
                    expected_roster=harnesses,
                )
                assert rep.verdict == "equivalent", rep
                assert rep.equivalence_scope == "canonical_python_db_state"

    # 2. Recoverable error (`last_ok=False`) in shared prefix -> fork_replay_completed == fork_replay_issued - 1 AND equivalent!
    with _LocalMockSGLangServer(_make_policy(True)) as srv_err:
        cli_err = SGLangHTTPClient(srv_err.base_url, tokenizer=tok)
        with IsolatedAppWorldPool(num_workers=4, backend="local_sqlite") as pool:
            cli_err.flush_cache(strict=True)
            im_e = run_parallel_independent_cohort(pool=pool, tasks=tasks[:1], harnesses=harnesses, tokenizer=tok, llm=cli_err)
            cli_err.flush_cache(strict=True)
            fm_e = run_parallel_forked_cohort(pool=pool, tasks=tasks[:1], harnesses=harnesses, tokenizer=tok, llm=cli_err)
            rep_e = verify_fork_equivalence(
                im_e.summaries_by_task_id[tasks[0].task_id],
                fm_e.summaries_by_task_id[tasks[0].task_id],
                require_full_state_digest=False,
                expected_roster=harnesses,
            )
            assert rep_e.verdict == "equivalent", rep_e
            forked_tr = [tr for tr in fm_e.summaries_by_task_id[tasks[0].task_id].traces.values() if tr.fork_replay_issued > 0]
            assert forked_tr and all(tr.fork_replay_completed == tr.fork_replay_issued - 1 for tr in forked_tr)

    # 3. Fail-fast fault injection: server fails on call #2 -> must raise cleanly & restore interval recording!
    with _LocalMockSGLangServer(_make_policy(False), fail_on_call_index=2) as srv_bad:
        cli_bad = SGLangHTTPClient(srv_bad.base_url, tokenizer=tok)
        with IsolatedAppWorldPool(num_workers=4, backend="local_sqlite") as pool:
            with pytest.raises(Exception):
                run_parallel_forked_cohort(
                    pool=pool, tasks=tasks, harnesses=harnesses, tokenizer=tok, llm=cli_bad,
                    expected_digest_kind=LOCAL_STATE_DIGEST_VERSION,
                )
            assert cli_bad._record_intervals is False


def test_checkpoint_duplicates_cross_phase_estimator_and_adapter_binding(tmp_path: pathlib.Path) -> None:
    # P0-7: Duplicate keys & cross-phase mismatch MUST raise ValueError!
    ckpt = tmp_path / "strict.jsonl"
    row = json.dumps({"phase": "p1", "task_id": "t1", "candidate": 0, "status": "ok", "tgc_pass": 1, "config_sha256": "aaa"})
    ckpt.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate checkpoint key"):
        _load_checkpoint_map(ckpt, ("task_id", "candidate"), expected_config_sha256="aaa", expected_phase="p1")

    ckpt.write_text(row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="phase mismatch"):
        _load_checkpoint_map(ckpt, ("task_id", "candidate"), expected_config_sha256="aaa", expected_phase="full")

    # P0-8: Conservative standalone family wave estimator (9 cells on 8 workers -> 2 waves!)
    est_s = _estimate_standalone_family_seconds([10.0] * 18, [50.0] * 18, cands_per_family=3, num_workers=8)
    assert est_s >= 180.0
    est_big = _estimate_standalone_family_seconds([30.0] * 18, [100.0] * 18, cands_per_family=3, num_workers=8)
    assert est_big == pytest.approx(1.25 * (2 * 30.0 + 2 * 100.0))

    # P0-10: SGLangAppWorldBackend MUST reject unbound calls & mismatched task manifests!
    tok = MockTestTokenizer()
    full_h = make_default_full_harnesses(max_steps=4)
    p1_h = make_default_p1_harnesses(max_steps=2)
    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv:
        cli = SGLangHTTPClient(srv.base_url, tokenizer=tok)
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
            be = SGLangAppWorldBackend(pool=pool, tokenizer=tok, llm_client=cli, full_harnesses=full_h, p1_harnesses=p1_h)
            dev_a = make_synthetic_appworld_split("dev")[:3]
            dev_b = make_synthetic_appworld_split("dev")[3:6]
            with pytest.raises(ProtectedSplitComplianceError, match="without an active begin_cohort_run"):
                be.run_p1_proxy(dev_a)
            be.begin_cohort_run("blk_a", dev_a)
            with pytest.raises(ProtectedSplitComplianceError, match="do not match the task manifest"):
                be.execute_cell_batch(dev_b, [(0, 0)])
            with pytest.raises(BackendCapabilityError, match="no-op warm treatments are forbidden"):
                be.apply_residency_treatment(0.9)


def test_path_d_pilot_end_to_end_local_sqlite_with_real_anchor_and_disjoint_stage_e(tmp_path: pathlib.Path) -> None:
    def _policy(in_ids: Tuple[int, ...], sp: Dict[str, Any]) -> Tuple[str, int]:
        rendered = bytes(in_ids).decode("utf-8", errors="ignore")
        if "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1" in rendered:
            return "READY", 0
        if "Produce a concise factual working-memory summary" in rendered:
            return "SUMMARY: ok.", 0
        n_tools = rendered.count("<tool_response>")
        if n_tools == 0:
            if "Scaffold Policy (Pre-Action State-Check" in rendered:
                return "<think>verify</think>\n```python\napi_set('status', 'done:' + TASK_ID)\nprint('SOLVED')\n```", 0
            return "<think>explore</think>\n```python\nprint('EXPLORE')\n```", 0
        return "<think>done</think>\nTASK_COMPLETE", 0

    # First run without anchor to generate exact deterministic S0 historical reference JSONLs!
    out_dir_seed = tmp_path / "path_d_attempt_seed"
    with _LocalMockSGLangServer(_policy) as srv:
        summary = _run_path_d_pilot(
            model_dir=tmp_path,
            appworld_root=tmp_path,
            sglang_url=srv.base_url,
            out_dir=out_dir_seed,
            num_workers=4,
            step_timeout_s=30.0,
            task_timeout_s=60.0,
            regime="A_same_oracle_deterministic",
            image_tag="test-local",
            deadline_epoch=None,
            anchor_phase1b_dir=None,
            amendment_id="S2-R1-PATH-D",
            pool_backend="local_sqlite",
            use_mock_tokenizer=True,
        )
        assert summary["stage_b"]["flush_sentinel_proof"]["verified_eviction"] is True
        assert summary["stage_b"]["flush_sentinel_proof"]["final_flush_ok"] is True
        assert summary["stage_b"]["isolation_and_reset_probe"]["all_passed"] is True
        assert summary["stage_b"]["isolation_and_reset_probe"]["checks"]["identical_raw_unstripped_transcripts"] is True
        assert summary["stage_d_screen_6fam"]["screen_gate_passed"] is True
        assert (out_dir_seed / "stage_d_screen_decision.json").exists()
        assert summary["stage_e"]["status"] == "measured"
        assert summary["stage_e"]["calibration_source"].startswith("strictly_disjoint_expanded_")
        assert summary["stage_e"]["exact_winner_match_vs_separate_reference"] is True
        assert summary["stage_e"]["ordered_reveal_waves_count"] >= 1
        assert (out_dir_seed / "stage_e_ordered_reveal_ledger.json").exists()

        # Construct genuine historical Phase-1b reference dir from the seed run's candidate 0 cells and run WITH anchor!
        anchor_dir = tmp_path / "hist_phase1b_ref"
        anchor_dir.mkdir()
        (anchor_dir / "phase1b_p1_cells.jsonl").write_text(
            (out_dir_seed / "stage_d_p1_cells.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (anchor_dir / "phase1b_full_cells.jsonl").write_text(
            (out_dir_seed / "stage_d_full_cells.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
        )
        out_dir_anc = tmp_path / "path_d_attempt_with_anchor"
        summary_anc = _run_path_d_pilot(
            model_dir=tmp_path,
            appworld_root=tmp_path,
            sglang_url=srv.base_url,
            out_dir=out_dir_anc,
            num_workers=4,
            step_timeout_s=30.0,
            task_timeout_s=60.0,
            regime="A_same_oracle_deterministic",
            image_tag="test-local",
            deadline_epoch=None,
            anchor_phase1b_dir=anchor_dir,
            amendment_id="S2-R1-PATH-D",
            pool_backend="local_sqlite",
            use_mock_tokenizer=True,
        )
        sd_dec = json.loads((out_dir_anc / "stage_d_screen_decision.json").read_text(encoding="utf-8"))
        assert sd_dec["anchor_reproduction"]["fresh_anchor_cells_executed"] == 6
        assert sd_dec["anchor_reproduction"]["reproduced_exact"] is True
        assert sd_dec["anchor_reproduction"]["historical_label_reuse_enabled"] is False
        assert sd_dec["anchor_reproduction"]["all_labels_fresh_this_run"] is True
        assert sd_dec["screen_6fam_timing"]["p1_total_fresh_cells_including_anchors"] == 72
        assert sd_dec["screen_6fam_timing"]["full_total_fresh_cells_including_anchors"] == 72
        assert sd_dec["screen_6fam_timing"]["historical_labels_reused"] == 0
        for fname in ("stage_d_p1_cells.jsonl", "stage_d_full_cells.jsonl"):
            rows_d = [json.loads(ln) for ln in (out_dir_anc / fname).read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(rows_d) >= 72
            assert all(r["label_source"] == "fresh_path_d" for r in rows_d)
        assert sd_dec["anchor_reproduction"]["same_run_stage_c_c0_vs_stage_d_s0"]["all_matched"] is True
        # Both Stage C control families (dev_fam_008 and dev_fam_014) run fresh S0 in screen -> 6 cross-checked tasks!
        assert len(sd_dec["anchor_reproduction"]["same_run_stage_c_c0_vs_stage_d_s0"]["checked_task_ids"]) == 6
        assert summary_anc["stage_e"]["ordered_reveal_waves_count"] >= 1

        # S2-R7 P0-6: Contradictory same-run labels between Stage C I_cold C0_full_history (tgc=0)
        # and Stage D fresh Full S0_anchor_v3 (tgc=1, matching history!) MUST fail closed BEFORE screen!
        synth_tasks = make_synthetic_appworld_split("dev")
        ranked_synth = rank_path_d_families(sorted({t.family_id for t in synth_tasks}))
        anc_fam0 = ranked_synth[0]
        anc_marker = f"{anc_fam0} variant 1"
        contradiction_dir = tmp_path / "hist_phase1b_contradiction"
        contradiction_dir.mkdir()
        c0_seen_calls = {"count": 0}
        c0_lock = threading.Lock()

        def _contradictory_policy(in_ids: Tuple[int, ...], sp: Dict[str, Any]) -> Tuple[str, int]:
            rendered = bytes(in_ids).decode("utf-8", errors="ignore")
            if "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1" in rendered:
                return "READY", 0
            if "Produce a concise factual working-memory summary" in rendered:
                return "SUMMARY: ok.", 0
            n_tools = rendered.count("<tool_response>")
            is_c0_or_s0 = "Scaffold Policy (" not in rendered
            is_full = int(sp.get("max_new_tokens", 1024)) >= 2048
            if n_tools == 0 and is_c0_or_s0 and is_full and (anc_marker in rendered):
                # Stage C runs anc_fam0 variant 1 in F_cold (1 call shared across C0-C3), I_cold (4 calls),
                # F_after_I (1 call) = 6 calls -> all 3 Stage C arms agree on tgc=0;
                # Stage D fresh Full S0 runs on call >= 7 -> flips to tgc=1 -> MUST fail closed!
                with c0_lock:
                    c0_seen_calls["count"] += 1
                    idx_c = c0_seen_calls["count"]
                if idx_c > 6:
                    return "<think>flip</think>\n```python\napi_set('status', 'done:' + TASK_ID)\nprint('FLIPPED')\n```", 0
            if n_tools == 0:
                return "<think>explore</think>\n```python\nprint('EXPLORE')\n```", 0
            return "<think>done</think>\nTASK_COMPLETE", 0

        (contradiction_dir / "phase1b_p1_cells.jsonl").write_text(
            (out_dir_seed / "stage_d_p1_cells.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (contradiction_dir / "phase1b_full_cells.jsonl").write_text(
            (out_dir_seed / "stage_d_full_cells.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
        )
        out_dir_contra = tmp_path / "path_d_attempt_contradiction"
        with _LocalMockSGLangServer(_contradictory_policy) as srv_contra:
            with pytest.raises(RuntimeError, match="FIXED-ORACLE CONTRADICTION"):
                _run_path_d_pilot(
                    model_dir=tmp_path,
                    appworld_root=tmp_path,
                    sglang_url=srv_contra.base_url,
                    out_dir=out_dir_contra,
                    num_workers=4,
                    step_timeout_s=30.0,
                    task_timeout_s=60.0,
                    regime="A_same_oracle_deterministic",
                    image_tag="test-local",
                    deadline_epoch=None,
                    anchor_phase1b_dir=contradiction_dir,
                    amendment_id="S2-R1-PATH-D",
                    pool_backend="local_sqlite",
                    use_mock_tokenizer=True,
                )
        assert not (out_dir_contra / "stage_d_screen_decision.json").exists()

        # Re-using a non-empty attempt directory (even containing ONLY a Stage E file!) MUST fail closed!
        dirty_dir = tmp_path / "dirty_stage_e_only"
        dirty_dir.mkdir()
        (dirty_dir / "stage_e_live_audit_cells.jsonl").write_text("{}\n", encoding="utf-8")
        with pytest.raises(SystemExit, match="not an empty attempt namespace"):
            _run_path_d_pilot(
                model_dir=tmp_path,
                appworld_root=tmp_path,
                sglang_url=srv.base_url,
                out_dir=dirty_dir,
                num_workers=4,
                step_timeout_s=30.0,
                task_timeout_s=60.0,
                regime="A_same_oracle_deterministic",
                image_tag="test-local",
                deadline_epoch=None,
                anchor_phase1b_dir=None,
                amendment_id="S2-R1-PATH-D",
                pool_backend="local_sqlite",
                use_mock_tokenizer=True,
            )


def test_stage_e_full_route_reveal_ledger_residency_and_protected_seal() -> None:
    # S2-R3 P0-8: Full route MUST populate ordered_reveal_ledger(), set post_p1_exec residency=None when P1 skipped,
    # AND protected splits MUST block ordered_reveal_ledger()!
    tok = MockTestTokenizer()
    full_h = make_path_d_scaffold_harnesses(mode="full", max_steps=3)
    p1_h = make_path_d_scaffold_harnesses(mode="p1", max_steps=2)
    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv:
        cli = SGLangHTTPClient(srv.base_url, tokenizer=tok)
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool:
            be = SGLangAppWorldBackend(pool=pool, tokenizer=tok, llm_client=cli, full_harnesses=full_h, p1_harnesses=p1_h)
            dev_tasks = make_synthetic_appworld_split("dev")[:6]
            be.begin_cohort_run("full_direct_blk", dev_tasks)
            rec_full = be.run_full_forked_cohort(dev_tasks, (0, 1, 2, 3), b_cells=16)
            assert rec_full.full_census_verified is True
            waves = be.ordered_reveal_ledger()
            assert len(waves) >= 1 and sum(len(w) for w in waves) == 6 * 4
            rd = be.residency_diagnostics()
            assert rd["p1_executed"] is False
            assert rd["p1_arrival_first_touch_residency"] is None
            assert rd["post_p1_watermark_probe_residency"] is None
            assert rd["post_p1_exec_first_touch_residency"] is None
            assert rd["direct_full_first_touch_residency"] is not None

            # Now test P1 -> watermark probe distinguishes arrival (~0) from post-P1 retention (>0)!
            cli.flush_cache(strict=True)
            be.begin_cohort_run("p1_then_full_blk", dev_tasks)
            _mat, _ms, p1_snap = be.run_p1_proxy(dev_tasks)
            rd2 = be.residency_diagnostics()
            assert rd2["p1_executed"] is True
            assert rd2["post_p1_watermark_probe_residency"] == p1_snap.estimated_task_residency
            assert rd2["post_p1_watermark_probe_residency"] > 0.5

            # S2-R5 P0-5: Unbiased per-request task-specific residency subtracting candidate LCP system prefix
            # from BOTH hits AND task-token denominator (Astra exact 2-prompt check: p=250/k=0 + p=250/k=200
            # with sys=100 -> 100 task hits, 200 task misses, 33 1/3% residency)!
            assert len(set(be._full_sys_prefix_by_name.values())) > 1
            be._reset_phase_first_touch_counters()
            be._record_first_touch(250, 0, sys_prefix_tokens=100)
            be._record_first_touch(250, 200, sys_prefix_tokens=100)
            snap_eq = be.observe_cache("post_exec")
            assert snap_eq.task_specific_hit_tokens == 100
            assert snap_eq.task_specific_miss_tokens == 200
            assert abs(snap_eq.estimated_task_residency - (1.0 / 3.0)) < 1e-9

            # Protected split MUST require Phase2ReleaseAuthorization bound to the backend's ACTUAL harness roster
            # on SGLangAppWorldBackend.begin_cohort_run, AND even when authorized MUST forbid ordered_reveal_ledger()
            # AND revealed_cell_reference_agreement()!
            from gateaudit.runner import Phase2ReleaseAuthorization
            prot_tasks = make_synthetic_appworld_split("test_normal")[:3]
            with pytest.raises(ProtectedSplitComplianceError, match="details redacted"):
                be.begin_cohort_run("prot_blk_unauth", prot_tasks)
            forged_roster_auth = Phase2ReleaseAuthorization.create_verified(
                dev_screen_manifest_sha256="a" * 64,
                harness_roster_sha256="b" * 64,
                selector_model_sha256="c" * 64,
            )
            be_forged = SGLangAppWorldBackend(
                pool=pool, tokenizer=tok, llm_client=cli, full_harnesses=full_h, p1_harnesses=p1_h,
                phase2_auth=forged_roster_auth,
            )
            with pytest.raises(ProtectedSplitComplianceError, match="details redacted"):
                be_forged.begin_cohort_run("prot_blk_forged", prot_tasks)
            valid_prot_auth = Phase2ReleaseAuthorization.create_verified(
                dev_screen_manifest_sha256="a" * 64,
                harness_roster_sha256=compute_harness_roster_sha256(full_h),
                selector_model_sha256="c" * 64,
            )
            be_auth = SGLangAppWorldBackend(
                pool=pool, tokenizer=tok, llm_client=cli, full_harnesses=full_h, p1_harnesses=p1_h,
                phase2_auth=valid_prot_auth,
            )
            be_auth.begin_cohort_run("prot_blk", prot_tasks)
            with pytest.raises(ProtectedSplitComplianceError, match="ordered_reveal_ledger"):
                be_auth.ordered_reveal_ledger()
            with pytest.raises(ProtectedSplitComplianceError, match="revealed_cell_reference_agreement"):
                be_auth.revealed_cell_reference_agreement()


def test_dev_only_appworld_tar_extraction_excludes_protected_splits(tmp_path: pathlib.Path) -> None:
    # S2-R3 P0-5 & S2-R4 P0-4: TRUE DEFAULT-DENY extractor verifies dev.txt SHA-256 BEFORE extracting,
    # rejects duplicate destinations, denies unexpected subtrees (e.g. data/secret_subtree/), and
    # NEVER materializes test_normal, test_challenge, or train!
    src = tmp_path / "src_tar_contents"
    (src / "data" / "datasets").mkdir(parents=True)
    (src / "data" / "datasets" / "dev.txt").write_text("aaa_1\naaa_2\n", encoding="utf-8")
    (src / "data" / "datasets" / "test_normal.txt").write_text("prot_1\n", encoding="utf-8")
    (src / "data" / "datasets" / "test_challenge.txt").write_text("chal_1\n", encoding="utf-8")
    (src / "data" / "base_dbs").mkdir(parents=True)
    (src / "data" / "base_dbs" / "base.db").write_text("base", encoding="utf-8")
    (src / "data" / "secret_subtree").mkdir(parents=True)
    (src / "data" / "secret_subtree" / "leak.txt").write_text("SHOULD_BE_DENIED", encoding="utf-8")
    (src / "data" / "tasks" / "aaa_1").mkdir(parents=True)
    (src / "data" / "tasks" / "aaa_1" / "specs.json").write_text("{}", encoding="utf-8")
    (src / "data" / "tasks" / "aaa_2").mkdir(parents=True)
    (src / "data" / "tasks" / "aaa_2" / "specs.json").write_text("{}", encoding="utf-8")
    (src / "data" / "tasks" / "prot_1").mkdir(parents=True)
    (src / "data" / "tasks" / "prot_1" / "specs.json").write_text("SECRET", encoding="utf-8")

    tar_p = tmp_path / "aw.tar"
    with tarfile.open(tar_p, "w") as tf:
        tf.add(src / "data", arcname="data")

    exp_sha = hashlib.sha256(json.dumps(["aaa_1", "aaa_2"], separators=(",", ":")).encode("utf-8")).hexdigest()
    # Wrong expected SHA MUST fail closed before extraction!
    with pytest.raises(RuntimeError, match="SHA-256 mismatch BEFORE extraction"):
        extract_dev_only_appworld_tar(tar_p, tmp_path / "out_bad", expected_dev_task_ids_sha256="0" * 64)

    out_ok = tmp_path / "out_ok"
    info = extract_dev_only_appworld_tar(tar_p, out_ok, expected_dev_task_ids_sha256=exp_sha)
    assert info["dev_task_count"] == 2
    assert info["default_deny_policy"] is True
    assert len(info["extracted_content_sha256"]) == 64
    assert (out_ok / "data" / "datasets" / "dev.txt").is_file()
    assert not (out_ok / "data" / "datasets" / "test_normal.txt").exists()
    assert not (out_ok / "data" / "datasets" / "test_challenge.txt").exists()
    assert not (out_ok / "data" / "secret_subtree").exists()
    assert (out_ok / "data" / "tasks" / "aaa_1" / "specs.json").is_file()
    assert not (out_ok / "data" / "tasks" / "prot_1").exists()

    # S2-R10 P0-4 & S2-R11 P0-3: Same dev.txt IDs with altered fixture bytes MUST produce a DIFFERENT
    # extracted_content_sha256 AND MUST be rejected BEFORE SGLang boot when pinning expected_extracted_content_sha256!
    (src / "data" / "tasks" / "aaa_1" / "specs.json").write_text('{"mutated": true}', encoding="utf-8")
    tar_p2 = tmp_path / "aw_mut.tar"
    with tarfile.open(tar_p2, "w") as tf:
        tf.add(src / "data", arcname="data")
    info2 = extract_dev_only_appworld_tar(tar_p2, tmp_path / "out_ok2", expected_dev_task_ids_sha256=exp_sha)
    assert info2["dev_task_ids_sha256"] == info["dev_task_ids_sha256"]
    assert info2["extracted_content_sha256"] != info["extracted_content_sha256"]
    out_rej = tmp_path / "out_mut_rejected"
    with pytest.raises(RuntimeError, match="Extracted dev fixture content SHA-256 mismatch"):
        extract_dev_only_appworld_tar(
            tar_p2,
            out_rej,
            expected_dev_task_ids_sha256=exp_sha,
            expected_extracted_content_sha256=info["extracted_content_sha256"],
        )
    assert not out_rej.exists()

    # Duplicate normalized destination via internal '.' / '//' aliasing MUST fail closed!
    dup_tar = tmp_path / "aw_dup.tar"
    with tarfile.open(dup_tar, "w") as tf:
        tf.add(src / "data" / "datasets" / "dev.txt", arcname="data/datasets/dev.txt")
        tf.add(src / "data" / "base_dbs" / "base.db", arcname="data/base_dbs/base.db")
        tf.add(src / "data" / "base_dbs" / "base.db", arcname="./data//./base_dbs/base.db")
    with pytest.raises(RuntimeError, match="Duplicate normalized tar destination"):
        extract_dev_only_appworld_tar(dup_tar, tmp_path / "out_dup", expected_dev_task_ids_sha256=exp_sha)


def test_wall_clock_watchdog_reaps_descendants_on_timeout_AND_normal_exit(tmp_path: pathlib.Path) -> None:
    # S2-R3 P0-3: Verify actual orphaned child PID is DEAD (`ProcessLookupError`) on BOTH timeout AND normal rc=0 exit!
    pid_file_to = tmp_path / "child_timeout.pid"
    wd = WallClockWatchdog(max_wall_seconds=0.4, grace_seconds=0.2)
    rc, timed_out, elapsed = wd.run_command([
        sys.executable,
        "-c",
        (
            f"import pathlib, subprocess, sys, time; "
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            f"pathlib.Path({str(pid_file_to)!r}).write_text(str(p.pid)); time.sleep(30)"
        ),
    ])
    assert timed_out is True and rc != 0 and elapsed < 4.0
    child_pid_to = int(pid_file_to.read_text().strip())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid_to, 0)

    # Normal exit (leader exits 0 after spawning sleeping descendant!) MUST ALSO reap descendant!
    pid_file_ok = tmp_path / "child_normal.pid"
    rc_ok, timed_out_ok, _ = wd.run_command([
        sys.executable,
        "-c",
        (
            f"import pathlib, subprocess, sys; "
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            f"pathlib.Path({str(pid_file_ok)!r}).write_text(str(p.pid))"
        ),
    ])
    assert timed_out_ok is False and rc_ok == 0
    child_pid_ok = int(pid_file_ok.read_text().strip())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid_ok, 0)

    # S2-R7 P0-3: Child trapping SIGTERM and exiting 0 returns (rc=0, timed_out=True), AND
    # authority reconciliation MUST NEVER allow driver_timed_out=True to settle as completed_ok!
    rc_trap, timed_out_trap, _ = wd.run_command([
        sys.executable,
        "-c",
        "import signal, sys, time; signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); time.sleep(30)",
    ])
    assert rc_trap == 0 and timed_out_trap is True

    _TO_AUTH = "c" * 64
    g_to = tmp_path / "to_guard"
    l_to = g_to / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_to, ledger_path=l_to)
    reserve_path_d_spend_slot(
        ledger_path=l_to, guard_root=g_to, attempt_id="att_to0",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.47, authority_code_sha256=_TO_AUTH,
    )
    t_to = build_volume_admission_ticket(
        attempt_id="att_to0", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="to0_token_" + "t" * 24,
        authority_code_sha256=_TO_AUTH,
    )
    (g_to / "tickets").mkdir(parents=True, exist_ok=True)
    (g_to / "tickets" / "att_to0.json").write_text(json.dumps(t_to), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_to, attempt_id="att_to0", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=t_to["ticket_token"], ledger_path=l_to,
        expected_authority_code_sha256=_TO_AUTH,
    )
    write_volume_terminal_marker(g_to, "att_to0", {
        "attempt_id": "att_to0", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T00:00:00Z",
        "ok": False, "driver_rc": 0, "driver_timed_out": True, "final_summary_present": False,
        "pre_commit_container_ns": 6_660_000_000_000, "pre_commit_container_s": 6660.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    r_to = reconcile_with_owner_terminal_evidence(
        guard_root=g_to, ledger_path=l_to, attempt_id="att_to0",
        requested_status="completed_ok", observed_cost_usd=8.72,
        expected_authority_code_sha256=_TO_AUTH,
    )
    assert r_to["status"] == "failed_verified_stopped"


def test_s2_r10_regressions_billing_recovery_authority_telemetry_and_redaction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as _dt
    import urllib.request as _ureq
    from gateaudit.runner import Phase2ReleaseAuthorization

    # 1. S2-R10 P0-1: Missing billing schema fields MUST fail closed (never infer 0)!
    base_summary = {
        "metered_cost": "15.67895839",
        "billed_cost": "0.00000000",
        "adjustments": {
            "credits": "-15.62000000",
            "free_storage": "-0.05895839",
            "network_egress_allowance": "0.00000000",
            "plan_cost": "0.00000000",
        },
        "metered_cost_breakdown": {
            "ephemeral_apps": "15.61722238",
            "deployed_apps": "0.00000000",
        },
    }
    base_rates = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }
    from decimal import Decimal as _Dec
    now_ok = _dt.datetime(2026, 11, 25, 22, 0, 0, tzinfo=_dt.timezone.utc)
    parsed_ok = parse_and_validate_modal_billing(base_summary, base_rates, platform_timeout_s=6840, now_utc=now_ok)
    assert _Dec(parsed_ok["billed_cost_exact"]) == _Dec("0")

    sum_no_plan = json.loads(json.dumps(base_summary))
    del sum_no_plan["adjustments"]["plan_cost"]
    with pytest.raises(RuntimeError, match="missing required key 'plan_cost'"):
        parse_and_validate_modal_billing(sum_no_plan, base_rates, platform_timeout_s=6840, now_utc=now_ok)

    sum_empty_brk = json.loads(json.dumps(base_summary))
    sum_empty_brk["metered_cost_breakdown"] = {}
    with pytest.raises(RuntimeError, match="missing required key 'ephemeral_apps'"):
        parse_and_validate_modal_billing(sum_empty_brk, base_rates, platform_timeout_s=6840, now_utc=now_ok)

    sum_no_deployed = json.loads(json.dumps(base_summary))
    del sum_no_deployed["metered_cost_breakdown"]["deployed_apps"]
    with pytest.raises(RuntimeError, match="missing required key 'deployed_apps'"):
        parse_and_validate_modal_billing(sum_no_deployed, base_rates, platform_timeout_s=6840, now_utc=now_ok)

    # Modal quantizes credits to $0.01: sub-cent compute accrual ($0.00492567) with exact zero billed & covered metered passes
    # conservatively deducting max(credits_used, compute_metered), while any gap > $0.01 fails closed!
    sum_cent_quant = {
        "metered_cost": "15.68895839",
        "billed_cost": "0E-8",
        "adjustments": {
            "credits": "-15.63000000",
            "free_storage": "-0.04679355",
            "network_egress_allowance": "-0.01216485",
            "plan_cost": "0E-8",
        },
        "metered_cost_breakdown": {
            "ephemeral_apps": "15.62980795",
            "deployed_apps": "0.00511772",
        },
    }
    p_cq = parse_and_validate_modal_billing(sum_cent_quant, base_rates, platform_timeout_s=6840, now_utc=now_ok)
    assert p_cq["remaining_free_credit_exact"] == "14.36507433"
    sum_over_cent = json.loads(json.dumps(sum_cent_quant))
    sum_over_cent["metered_cost_breakdown"]["deployed_apps"] = "0.02000000"  # gap $0.0198 > $0.01
    with pytest.raises(RuntimeError, match="rounding quantum"):
        parse_and_validate_modal_billing(sum_over_cent, base_rates, platform_timeout_s=6840, now_utc=now_ok)

    # 2. S2-R10 P0-2: Ledger recovery MUST reject completed preflight with estimated_run_cost_usd > reconciled_cost_usd,
    #    aborted_before_dispatch with invoice_verified=True, and unverified_stop below recorded estimate!
    _R10_AUTH = "d" * 64
    g_est = tmp_path / "r10_est_floor"
    (g_est / "claimed").mkdir(parents=True)
    (g_est / "claimed" / "pf_over.claim.json").write_text(
        json.dumps({"attempt_id": "pf_over", "mode": "preflight", "claimed_utc": "2026-11-25T00:00:00Z", "authority_code_sha256": _R10_AUTH}),
        encoding="utf-8",
    )
    write_volume_terminal_marker(g_est, "pf_over", {
        "attempt_id": "pf_over", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T00:05:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_s": 300.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    l_est = g_est / "ledger.json"
    l_est.write_text(json.dumps({
        "version": "gateaudit_spend_ledger_v2",
        "bootstrapped_utc": "2026-11-25T00:00:00Z",
        "cumulative_ceiling_usd": 11.50,
        "attempts": {
            "pf_over": {
                "attempt_id": "pf_over", "mode": "preflight", "status": "completed_ok",
                "claimed_utc": "2026-11-25T00:00:00Z", "reconciled_utc": "2026-11-25T00:05:00Z",
                "projected_max_usd": 0.7854, "estimated_run_cost_usd": 3.00, "reconciled_cost_usd": 0.7854,
                "invoice_verified": False, "authority_code_sha256": _R10_AUTH,
            }
        },
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reserve_path_d_spend_slot(
            ledger_path=l_est, guard_root=g_est, attempt_id="att_next_after_est",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.38, authority_code_sha256=_R10_AUTH,
        )

    g_abinv = tmp_path / "r10_aborted_inv"
    g_abinv.mkdir(parents=True)
    l_abinv = g_abinv / "ledger.json"
    l_abinv.write_text(json.dumps({
        "version": "gateaudit_spend_ledger_v2",
        "bootstrapped_utc": "2026-11-25T00:00:00Z",
        "cumulative_ceiling_usd": 11.50,
        "attempts": {
            "ab_inv": {
                "attempt_id": "ab_inv", "mode": "path_d_pilot", "status": "aborted_before_dispatch",
                "claimed_utc": None, "reconciled_utc": "2026-11-25T00:01:00Z",
                "projected_max_usd": 8.9536, "reconciled_cost_usd": 0.0, "invoice_verified": True,
                "authority_code_sha256": _R10_AUTH,
            }
        },
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reserve_path_d_spend_slot(
            ledger_path=l_abinv, guard_root=g_abinv, attempt_id="att_next_after_abinv",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.38, authority_code_sha256=_R10_AUTH,
        )

    # 3. S2-R10 P0-3: Attempt-bound authority_code_sha256 persisted on reserve+ticket and enforced BEFORE claim & reconcile!
    auth_a = "a" * 64
    auth_b = "b" * 64
    g_auth = tmp_path / "r10_auth_bind"
    l_auth = g_auth / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_auth, ledger_path=l_auth)
    r_auth = reserve_path_d_spend_slot(
        ledger_path=l_auth, guard_root=g_auth, attempt_id="att_auth1",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.38,
        authority_code_sha256=auth_a,
    )
    assert r_auth["authority_code_sha256"] == auth_a
    t_auth = build_volume_admission_ticket(
        attempt_id="att_auth1", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="auth_tok_" + "z" * 24,
        authority_code_sha256=auth_a,
    )
    assert t_auth["authority_code_sha256"] == auth_a
    (g_auth / "tickets").mkdir(parents=True, exist_ok=True)
    (g_auth / "tickets" / "att_auth1.json").write_text(json.dumps(t_auth), encoding="utf-8")
    with pytest.raises(RuntimeError, match="authority_code_sha256"):
        claim_volume_admission_ticket(
            guard_root=g_auth, attempt_id="att_auth1", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token=t_auth["ticket_token"],
            ledger_path=l_auth, expected_authority_code_sha256=auth_b,
        )
    assert not (g_auth / "claimed" / "att_auth1.claim.json").exists()
    claim_volume_admission_ticket(
        guard_root=g_auth, attempt_id="att_auth1", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=t_auth["ticket_token"],
        ledger_path=l_auth, expected_authority_code_sha256=auth_a,
    )
    with pytest.raises(RuntimeError, match="authority_code_sha256"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_auth, ledger_path=l_auth, attempt_id="att_auth1",
            requested_status="unverified_stop", observed_cost_usd=8.9536,
            expected_authority_code_sha256=auth_b,
        )
    # Verify attempt was NOT mutated by mismatched reconcile and still settles cleanly under auth_a!
    r_auth_ok = reconcile_with_owner_terminal_evidence(
        guard_root=g_auth, ledger_path=l_auth, attempt_id="att_auth1",
        requested_status="unverified_stop", observed_cost_usd=8.9536,
        expected_authority_code_sha256=auth_a,
    )
    assert r_auth_ok["status"] == "unverified_stop"

    # 4. S2-R10 P1-1:
    #    (a) Cancellation immediately before transport (`build_opener` -> final pre-open check) MUST NOT record
    #        a bogus `dispatched_error` interval or increment `_dispatched_calls`!
    tok = MockTestTokenizer()
    ev_pre = threading.Event()
    orig_build_opener = _ureq.build_opener
    def _cancelling_build_opener(*args: Any, **kwargs: Any) -> Any:
        ev_pre.set()
        return orig_build_opener(*args, **kwargs)
    with _LocalMockSGLangServer(lambda _i, _s: ("ok", 0)) as srv_p1:
        cli_pre = SGLangHTTPClient(srv_p1.base_url, tokenizer=tok, record_request_intervals=True)
        monkeypatch.setattr(_ureq, "build_opener", _cancelling_build_opener)
        try:
            with pytest.raises(RuntimeError, match="cancelled before transport dispatch"):
                cli_pre.generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42, cancel_event=ev_pre)
        finally:
            monkeypatch.setattr(_ureq, "build_opener", orig_build_opener)
        assert cli_pre._dispatched_calls == 0
        assert cli_pre.pop_request_intervals() == ()

    #    (b) Late-returning in-flight request finishing AFTER arm teardown calls `set_record_request_intervals(False)`
    #        MUST STILL record its `cancelled_after_dispatch` interval on the arm's captured recorder!
    entered_srv = threading.Event()
    release_srv = threading.Event()
    ev_late = threading.Event()
    def _slow_policy(_i: Tuple[int, ...], _s: Dict[str, Any]) -> Tuple[str, int]:
        entered_srv.set()
        release_srv.wait(timeout=5.0)
        return "ok", 0
    with _LocalMockSGLangServer(_slow_policy) as srv_late:
        cli_late = SGLangHTTPClient(srv_late.base_url, tokenizer=tok, record_request_intervals=True)
        exc_box: List[BaseException] = []
        def _worker() -> None:
            try:
                cli_late.generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42, cancel_event=ev_late)
            except BaseException as exc:
                exc_box.append(exc)
        th = threading.Thread(target=_worker)
        th.start()
        assert entered_srv.wait(timeout=5.0)
        ev_late.set()
        cli_late.set_record_request_intervals(False)  # Arm teardown turns off recording BEFORE server replies!
        release_srv.set()
        th.join(timeout=5.0)
        assert len(exc_box) == 1 and "cancelled during generation" in str(exc_box[0])
        late_ivs = cli_late.pop_request_intervals()
        assert len(late_ivs) == 1 and late_ivs[0].finish_reason == "cancelled_after_dispatch"

    # 5. S2-R10 P1-2: Protected loader MUST redact Path.resolve() and Path.is_dir() PermissionError without leaking paths!
    valid_prot_auth = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="a" * 64,
        harness_roster_sha256="b" * 64,
        selector_model_sha256="c" * 64,
    )
    def _boom_resolve(self: pathlib.Path, *a: Any, **kw: Any) -> pathlib.Path:
        raise PermissionError("/private/secret_test_normal_root/cannot_resolve")
    monkeypatch.setattr(pathlib.Path, "resolve", _boom_resolve)
    with pytest.raises(RuntimeError) as exc_info_res:
        load_real_appworld_tasks(
            pathlib.Path("/private/secret_test_normal_root"), split="test_normal", phase2_auth=valid_prot_auth
        )
    assert str(exc_info_res.value) == "Protected split task loading failed (details redacted)."
    assert "secret_test_normal_root" not in str(exc_info_res.value)
    assert exc_info_res.value.__cause__ is None and exc_info_res.value.__suppress_context__ is True
    monkeypatch.undo()

    def _boom_isdir(self: pathlib.Path) -> bool:
        raise PermissionError("/private/secret_test_normal_isdir/data")
    monkeypatch.setattr(pathlib.Path, "is_dir", _boom_isdir)
    with pytest.raises(RuntimeError) as exc_info_dir:
        load_real_appworld_tasks(tmp_path, split="test_normal", phase2_auth=valid_prot_auth)
    assert str(exc_info_dir.value) == "Protected split task loading failed (details redacted)."
    assert "secret_test_normal_isdir" not in str(exc_info_dir.value)
    assert exc_info_dir.value.__cause__ is None and exc_info_dir.value.__suppress_context__ is True


def test_s2_r11_regressions_attestation_abort_duration_fixture_timing_drain_and_auth(
    tmp_path: pathlib.Path,
) -> None:
    from gateaudit.runner import Phase2ReleaseAuthorization
    from scripts.h100_driver import evaluate_stage_c_speed_gate

    auth_a = "1" * 64
    auth_b = "2" * 64

    # 1. S2-R11 P0-1a: Missing bootstrap header, missing invoice_verified, or missing authority_code_sha256 MUST fail closed!
    for label, payload in (
        ("no_bootstrap_hdr", {"version": "gateaudit_spend_ledger_v2", "attempts": {}}),
        (
            "missing_invoice_verified",
            {
                "version": "gateaudit_spend_ledger_v2",
                "bootstrapped_utc": "2026-11-25T00:00:00Z",
                "cumulative_ceiling_usd": 11.50,
                "attempts": {
                    "a1": {
                        "attempt_id": "a1", "mode": "path_d_pilot", "status": "aborted_before_dispatch",
                        "claimed_utc": None, "reconciled_utc": "2026-11-25T00:01:00Z",
                        "projected_max_usd": 8.9536, "reconciled_cost_usd": 0.0,
                        "authority_code_sha256": auth_a,
                    }
                },
            },
        ),
        (
            "missing_authority_sha",
            {
                "version": "gateaudit_spend_ledger_v2",
                "bootstrapped_utc": "2026-11-25T00:00:00Z",
                "cumulative_ceiling_usd": 11.50,
                "attempts": {
                    "a1": {
                        "attempt_id": "a1", "mode": "path_d_pilot", "status": "aborted_before_dispatch",
                        "claimed_utc": None, "reconciled_utc": "2026-11-25T00:01:00Z",
                        "projected_max_usd": 8.9536, "reconciled_cost_usd": 0.0,
                        "invoice_verified": False,
                    }
                },
            },
        ),
    ):
        g_m = tmp_path / f"r11_{label}"
        g_m.mkdir(parents=True)
        l_m = g_m / "ledger.json"
        l_m.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
            reserve_path_d_spend_slot(
                ledger_path=l_m, guard_root=g_m, attempt_id="att_next",
                projected_max_usd=8.9536, remaining_free_credit_usd=14.36, authority_code_sha256=auth_a,
            )

    # 2. S2-R11 P0-1b: Ticket at revision B alongside ledger/caller revision A MUST fail reconcile on BOTH
    #    reserved->aborted_before_dispatch (leaving ticket ON DISK!) AND claimed->completed_ok (leaving ledger unchanged)!
    g_tk = tmp_path / "r11_ticket_mismatch_abort"
    l_tk = g_tk / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_tk, ledger_path=l_tk)
    reserve_path_d_spend_slot(
        ledger_path=l_tk, guard_root=g_tk, attempt_id="att_tkab",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.36, authority_code_sha256=auth_a,
    )
    tk_b = build_volume_admission_ticket(
        attempt_id="att_tkab", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tk_b_" + "x" * 24,
        authority_code_sha256=auth_b,
    )
    (g_tk / "tickets").mkdir(parents=True, exist_ok=True)
    tk_p = g_tk / "tickets" / "att_tkab.json"
    tk_p.write_text(json.dumps(tk_b), encoding="utf-8")
    before_l = l_tk.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="ticket record mismatch"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_tk, ledger_path=l_tk, attempt_id="att_tkab",
            requested_status="aborted_before_dispatch", observed_cost_usd=0.0,
            expected_authority_code_sha256=auth_a,
            dispatch_confirmed_not_started=True,
        )
    assert tk_p.exists()  # Mismatched ticket MUST NOT be deleted!
    assert l_tk.read_text(encoding="utf-8") == before_l

    g_tk2 = tmp_path / "r11_ticket_mismatch_post_claim"
    l_tk2 = g_tk2 / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_tk2, ledger_path=l_tk2)
    reserve_path_d_spend_slot(
        ledger_path=l_tk2, guard_root=g_tk2, attempt_id="att_tkcl",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.36, authority_code_sha256=auth_a,
    )
    tk_a = build_volume_admission_ticket(
        attempt_id="att_tkcl", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tk_a_" + "y" * 24,
        authority_code_sha256=auth_a,
    )
    (g_tk2 / "tickets").mkdir(parents=True, exist_ok=True)
    tk2_p = g_tk2 / "tickets" / "att_tkcl.json"
    tk2_p.write_text(json.dumps(tk_a), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_tk2, attempt_id="att_tkcl", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=tk_a["ticket_token"],
        ledger_path=l_tk2, expected_authority_code_sha256=auth_a,
    )
    # Verify claim record persists authority_code_sha256!
    cl_rec = json.loads((g_tk2 / "claimed" / "att_tkcl.claim.json").read_text(encoding="utf-8"))
    assert cl_rec["authority_code_sha256"] == auth_a
    write_volume_terminal_marker(g_tk2, "att_tkcl", {
        "attempt_id": "att_tkcl", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T00:05:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_s": 300.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    # Mutate ticket to revision B -> post-claim reconcile MUST fail closed leaving ledger unchanged!
    tk_a["authority_code_sha256"] = auth_b
    tk2_p.write_text(json.dumps(tk_a), encoding="utf-8")
    before_l2 = l_tk2.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="ticket record mismatch"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_tk2, ledger_path=l_tk2, attempt_id="att_tkcl",
            requested_status="completed_ok", observed_cost_usd=0.50,
            expected_authority_code_sha256=auth_a,
        )
    assert l_tk2.read_text(encoding="utf-8") == before_l2

    # 3. S2-R11 P0-2a: Replaying finalized aborted_before_dispatch with observed_cost_usd=1.0 MUST fail closed
    #    BEFORE writing (and leave ledger valid at $0.00)!
    g_ab2 = tmp_path / "r11_abort_replay"
    l_ab2 = g_ab2 / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_ab2, ledger_path=l_ab2)
    reserve_path_d_spend_slot(
        ledger_path=l_ab2, guard_root=g_ab2, attempt_id="att_ab_rep",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.36, authority_code_sha256=auth_a,
    )
    r_ab0 = reconcile_with_owner_terminal_evidence(
        guard_root=g_ab2, ledger_path=l_ab2, attempt_id="att_ab_rep",
        requested_status="aborted_before_dispatch", observed_cost_usd=0.0,
        expected_authority_code_sha256=auth_a,
        dispatch_confirmed_not_started=True,
    )
    assert r_ab0["status"] == "aborted_before_dispatch" and r_ab0["reconciled_cost_usd"] == 0.0
    # Idempotent zero replay succeeds:
    assert reconcile_with_owner_terminal_evidence(
        guard_root=g_ab2, ledger_path=l_ab2, attempt_id="att_ab_rep",
        requested_status="aborted_before_dispatch", observed_cost_usd=0.0,
        expected_authority_code_sha256=auth_a,
        dispatch_confirmed_not_started=True,
    )["reconciled_cost_usd"] == 0.0
    # Positive replay MUST fail closed BEFORE writing, and subsequent reservation MUST still read a clean ledger!
    with pytest.raises(RuntimeError, match="idempotent only at exact \\$0.00"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_ab2, ledger_path=l_ab2, attempt_id="att_ab_rep",
            requested_status="aborted_before_dispatch", observed_cost_usd=1.0,
            expected_authority_code_sha256=auth_a,
            dispatch_confirmed_not_started=True,
        )
    reserve_path_d_spend_slot(
        ledger_path=l_ab2, guard_root=g_ab2, attempt_id="att_after_ab_rep",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.36, authority_code_sha256=auth_a,
    )

    # 4. S2-R11 P0-2b: Uncertain stops (`unverified_stop`, `ambiguous_remote_disconnect`) MUST enforce
    #    available owner-duration floor (10,000s -> $13.0900) on BOTH write AND recovery!
    for unc_st in ("unverified_stop", "ambiguous_remote_disconnect"):
        g_u = tmp_path / f"r11_{unc_st}_dur"
        l_u = g_u / "ledger.json"
        bootstrap_spend_ledger(guard_root=g_u, ledger_path=l_u)
        reserve_path_d_spend_slot(
            ledger_path=l_u, guard_root=g_u, attempt_id="att_long",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.36, authority_code_sha256=auth_a,
        )
        tk_u = build_volume_admission_ticket(
            attempt_id="att_long", mode="path_d_pilot", max_allocation_minutes=114,
            platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tku_" + "m" * 24,
            authority_code_sha256=auth_a,
        )
        (g_u / "tickets").mkdir(parents=True, exist_ok=True)
        (g_u / "tickets" / "att_long.json").write_text(json.dumps(tk_u), encoding="utf-8")
        claim_volume_admission_ticket(
            guard_root=g_u, attempt_id="att_long", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token=tk_u["ticket_token"],
            ledger_path=l_u, expected_authority_code_sha256=auth_a,
        )
        write_volume_terminal_marker(g_u, "att_long", {
            "attempt_id": "att_long", "mode": "path_d_pilot", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T02:46:40Z",
            "ok": False, "driver_rc": -9, "driver_timed_out": True, "final_summary_present": False,
            "pre_commit_container_s": 10000.0, "fatal_error": "long_run",
            "driver_pg_verified_dead": False, "sglang_pg_verified_dead": True, "teardown_error": "pg_alive",
        })
        r_u = reconcile_with_owner_terminal_evidence(
            guard_root=g_u, ledger_path=l_u, attempt_id="att_long",
            requested_status=unc_st, observed_cost_usd=0.0, expected_authority_code_sha256=auth_a,
        )
        assert r_u["status"] == unc_st and r_u["reconciled_cost_usd"] == 13.09
        # Now lower reconciled_cost_usd to $8.9536 on disk -> recovery MUST reject as LEDGER CORRUPT!
        raw_u = json.loads(l_u.read_text(encoding="utf-8"))
        raw_u["attempts"]["att_long"]["reconciled_cost_usd"] = 8.9536
        raw_u["attempts"]["att_long"]["estimated_run_cost_usd"] = 8.9536
        l_u.write_text(json.dumps(raw_u), encoding="utf-8")
        with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
            reserve_path_d_spend_slot(
                ledger_path=l_u, guard_root=g_u, attempt_id="att_after_u",
                projected_max_usd=8.9536, remaining_free_credit_usd=14.36, authority_code_sha256=auth_a,
            )

    # 5. S2-R11 P0-3: Pre-SGLang launcher helper `prepare_verified_dev_appworld_dir` MUST reject mutated dev fixture!
    from gateaudit.live_sglang import compute_extracted_dev_content_sha256, prepare_verified_dev_appworld_dir

    src_f = tmp_path / "r11_fixture_src"
    (src_f / "data" / "datasets").mkdir(parents=True)
    (src_f / "data" / "datasets" / "dev.txt").write_text("fam1_1\nfam1_2\n", encoding="utf-8")
    (src_f / "data" / "tasks" / "fam1_1").mkdir(parents=True)
    (src_f / "data" / "tasks" / "fam1_1" / "specs.json").write_text('{"v":1}', encoding="utf-8")
    (src_f / "data" / "tasks" / "fam1_2").mkdir(parents=True)
    (src_f / "data" / "tasks" / "fam1_2" / "specs.json").write_text('{"v":1}', encoding="utf-8")
    tar_orig = tmp_path / "orig.tar"
    with tarfile.open(tar_orig, "w") as tf:
        tf.add(src_f / "data", arcname="data")
    tid_sha_f = hashlib.sha256(json.dumps(["fam1_1", "fam1_2"], separators=(",", ":")).encode("utf-8")).hexdigest()
    ranked_sha_f = hashlib.sha256(json.dumps(list(rank_path_d_families(["fam1"])), separators=(",", ":")).encode("utf-8")).hexdigest()
    out_orig = tmp_path / "ext_orig"
    info_orig = extract_dev_only_appworld_tar(tar_orig, out_orig, expected_dev_task_ids_sha256=tid_sha_f)
    assert info_orig["extracted_content_sha256"] == compute_extracted_dev_content_sha256(out_orig)
    # Matching pinned archive succeeds via exact pre-SGLang launcher helper:
    info_prep, r_prep = prepare_verified_dev_appworld_dir(
        tar_orig,
        tmp_path / "ext_prep_ok",
        expected_dev_task_ids_sha256=tid_sha_f,
        expected_extracted_content_sha256=info_orig["extracted_content_sha256"],
        expected_ranked_families_sha256=ranked_sha_f,
    )
    assert info_prep["extracted_content_sha256"] == info_orig["extracted_content_sha256"] and r_prep == ranked_sha_f
    # Mutated specs.json with identical dev.txt IDs MUST be rejected BEFORE SGLang boot and cleaned up!
    (src_f / "data" / "tasks" / "fam1_1" / "specs.json").write_text('{"v":2}', encoding="utf-8")
    tar_mut = tmp_path / "mut.tar"
    with tarfile.open(tar_mut, "w") as tf:
        tf.add(src_f / "data", arcname="data")
    out_mut = tmp_path / "ext_mut"
    with pytest.raises(RuntimeError, match="Extracted dev fixture content SHA-256 mismatch"):
        prepare_verified_dev_appworld_dir(
            tar_mut,
            out_mut,
            expected_dev_task_ids_sha256=tid_sha_f,
            expected_extracted_content_sha256=info_orig["extracted_content_sha256"],
            expected_ranked_families_sha256=ranked_sha_f,
        )
    assert not out_mut.exists()

    # 6. S2-R11 P1-1: Stage C exact integer-nanosecond 10% inclusive boundary!
    assert evaluate_stage_c_speed_gate([(1_000_000_000, 900_000_000), (1_000_000_000, 900_000_000)]) == (True, True)
    assert evaluate_stage_c_speed_gate([(1_000_000_000, 900_000_001), (1_000_000_000, 900_000_000)]) == (True, False)
    assert evaluate_stage_c_speed_gate([(1_000_000_000, 1_000_000_000), (1_000_000_000, 500_000_000)]) == (False, False)

    # 7. S2-R11 P1-2: Late cancellation MUST survive cancel -> disable recording -> pop -> release -> pop!
    tok = MockTestTokenizer()
    ent_ev = threading.Event()
    rel_ev = threading.Event()
    can_ev = threading.Event()
    def _hold_srv(_i: Tuple[int, ...], _s: Dict[str, Any]) -> Tuple[str, int]:
        ent_ev.set()
        rel_ev.wait(timeout=5.0)
        return "ok", 0
    with _LocalMockSGLangServer(_hold_srv) as srv_dr:
        cli_dr = SGLangHTTPClient(srv_dr.base_url, tokenizer=tok, record_request_intervals=True)
        errs: List[BaseException] = []
        def _w() -> None:
            try:
                cli_dr.generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42, cancel_event=can_ev)
            except BaseException as exc:
                errs.append(exc)
        t_w = threading.Thread(target=_w)
        t_w.start()
        assert ent_ev.wait(timeout=5.0)
        can_ev.set()
        cli_dr.set_record_request_intervals(False)
        assert cli_dr.pop_request_intervals() == ()  # First drain BEFORE late worker settles!
        rel_ev.set()
        t_w.join(timeout=5.0)
        assert len(errs) == 1
        second_pop = cli_dr.pop_request_intervals()
        assert len(second_pop) == 1 and second_pop[0].finish_reason == "cancelled_after_dispatch"

    # 8. S2-R11 P1-3: Protected loader authorization failure MUST NOT echo invalid approved_split!
    bad_auth = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="a" * 64,
        harness_roster_sha256="b" * 64,
        selector_model_sha256="c" * 64,
    )
    object.__setattr__(bad_auth, "approved_split", "secret_invalid_split_xyz")
    with pytest.raises(ProtectedSplitComplianceError) as exc_bad_auth:
        load_real_appworld_tasks(tmp_path, split="test_normal", phase2_auth=bad_auth)
    assert str(exc_bad_auth.value) == "Protected split authorization failed (details redacted)."
    assert "secret_invalid_split_xyz" not in str(exc_bad_auth.value)


def test_s2_r12_regressions_rate_abort_billing_exit_lock_cancel_and_deadline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as _dt
    import time as _time
    import urllib.request as _urllib_req
    import scripts.h100_driver as _h100_drv
    from gateaudit.runner import Phase2ReleaseAuthorization

    auth_a = "a" * 64

    # 1a. S2-R12 P0-1a: Recovered reserved row at $5/hr ($9.50 > $9.00) + old $8.9536 ticket MUST fail
    #     recovery AND claim BEFORE creating any .claim.json file!
    g_over = tmp_path / "r12_over_cap_rate"
    l_over = g_over / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_over, ledger_path=l_over)
    reserve_path_d_spend_slot(
        ledger_path=l_over, guard_root=g_over, attempt_id="att_over",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.35, authority_code_sha256=auth_a,
    )
    tk_over = build_volume_admission_ticket(
        attempt_id="att_over", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tkover_" + "q" * 24,
        authority_code_sha256=auth_a,
    )
    (g_over / "tickets").mkdir(parents=True, exist_ok=True)
    (g_over / "tickets" / "att_over.json").write_text(json.dumps(tk_over), encoding="utf-8")
    raw_over = json.loads(l_over.read_text(encoding="utf-8"))
    raw_over["attempts"]["att_over"]["effective_rate_usd_hr"] = 5.0
    raw_over["attempts"]["att_over"]["effective_rate_usd_hr_exact"] = "5.0"
    raw_over["attempts"]["att_over"]["unrounded_quote_usd_exact"] = "9.5"
    l_over.write_text(json.dumps(raw_over), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        claim_volume_admission_ticket(
            guard_root=g_over, attempt_id="att_over", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token=tk_over["ticket_token"],
            ledger_path=l_over, expected_authority_code_sha256=auth_a,
        )
    assert not (g_over / "claimed" / "att_over.claim.json").exists()

    # Also test valid higher rate ($4.72/hr -> $8.9680 <= $9.00) paired with stale $8.9536 ticket -> REJECTED!
    g_stale = tmp_path / "r12_stale_ticket"
    l_stale = g_stale / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_stale, ledger_path=l_stale)
    reserve_path_d_spend_slot(
        ledger_path=l_stale, guard_root=g_stale, attempt_id="att_stale",
        projected_max_usd=8.9680, remaining_free_credit_usd=14.35,
        effective_rate_usd_hr="4.72", authority_code_sha256=auth_a,
    )
    tk_stale = build_volume_admission_ticket(
        attempt_id="att_stale", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tkstale_" + "s" * 24,
        authority_code_sha256=auth_a,
    )
    (g_stale / "tickets").mkdir(parents=True, exist_ok=True)
    (g_stale / "tickets" / "att_stale.json").write_text(json.dumps(tk_stale), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        claim_volume_admission_ticket(
            guard_root=g_stale, attempt_id="att_stale", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token=tk_stale["ticket_token"],
            ledger_path=l_stale, expected_authority_code_sha256=auth_a,
        )
    assert not (g_stale / "claimed" / "att_stale.claim.json").exists()

    # 1b. S2-R12 P0-1b: Settled row with contradictory numeric rate 4.7124 vs exact rate "0.1" + 10,000s marker
    #     MUST fail recovery as LEDGER CORRUPT (and valid 4.7124 at $8.9536 also fails below $13.0900 floor)!
    g_cr = tmp_path / "r12_contradictory_rate"
    l_cr = g_cr / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_cr, ledger_path=l_cr)
    reserve_path_d_spend_slot(
        ledger_path=l_cr, guard_root=g_cr, attempt_id="att_cr",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.35, authority_code_sha256=auth_a,
    )
    tk_cr = build_volume_admission_ticket(
        attempt_id="att_cr", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tkcr_" + "c" * 24,
        authority_code_sha256=auth_a,
    )
    (g_cr / "tickets").mkdir(parents=True, exist_ok=True)
    (g_cr / "tickets" / "att_cr.json").write_text(json.dumps(tk_cr), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_cr, attempt_id="att_cr", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=tk_cr["ticket_token"],
        ledger_path=l_cr, expected_authority_code_sha256=auth_a,
    )
    write_volume_terminal_marker(g_cr, "att_cr", {
        "attempt_id": "att_cr", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T00:00:00Z", "terminal_utc": "2026-11-25T02:46:40Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 10_000_000_000_000, "pre_commit_container_s": 10000.0, "fatal_error": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    r_cr = reconcile_with_owner_terminal_evidence(
        guard_root=g_cr, ledger_path=l_cr, attempt_id="att_cr",
        requested_status="completed_ok", observed_cost_usd=0.0, expected_authority_code_sha256=auth_a,
    )
    assert r_cr["reconciled_cost_usd"] == 13.09
    # Tamper exact rate to "0.1" and lower reconciled cost to $8.9536 -> MUST fail recovery!
    raw_cr = json.loads(l_cr.read_text(encoding="utf-8"))
    raw_cr["attempts"]["att_cr"]["effective_rate_usd_hr_exact"] = "0.1"
    raw_cr["attempts"]["att_cr"]["reconciled_cost_usd"] = 8.9536
    raw_cr["attempts"]["att_cr"]["estimated_run_cost_usd"] = 8.9536
    l_cr.write_text(json.dumps(raw_cr), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reserve_path_d_spend_slot(
            ledger_path=l_cr, guard_root=g_cr, attempt_id="att_cr_next",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.35, authority_code_sha256=auth_a,
        )

    # 2. S2-R12 P0-2: First-time abort with positive cost OR missing dispatch_confirmed_not_started MUST refuse
    #    before revocation/mutation; finalized abort replay with 1e-13 OR without confirmation MUST refuse!
    g_ab = tmp_path / "r12_abort_exact"
    l_ab = g_ab / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_ab, ledger_path=l_ab)
    reserve_path_d_spend_slot(
        ledger_path=l_ab, guard_root=g_ab, attempt_id="att_ab12",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.35, authority_code_sha256=auth_a,
    )
    tk_ab = build_volume_admission_ticket(
        attempt_id="att_ab12", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tkab12_" + "a" * 24,
        authority_code_sha256=auth_a,
    )
    (g_ab / "tickets").mkdir(parents=True, exist_ok=True)
    tk_ab_path = g_ab / "tickets" / "att_ab12.json"
    tk_ab_path.write_text(json.dumps(tk_ab), encoding="utf-8")
    ledger_before_ab = l_ab.read_text(encoding="utf-8")
    # (a) First abort with observed_cost_usd=1.0 -> REFUSED, ticket & reserved blocking row untouched!
    with pytest.raises(RuntimeError, match="requires exact \\$0.00"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_ab, ledger_path=l_ab, attempt_id="att_ab12",
            requested_status="aborted_before_dispatch", observed_cost_usd=1.0,
            expected_authority_code_sha256=auth_a, dispatch_confirmed_not_started=True,
        )
    assert tk_ab_path.exists() and l_ab.read_text(encoding="utf-8") == ledger_before_ab
    # (b) First abort with observed_cost_usd=1e-13 -> REFUSED!
    with pytest.raises(RuntimeError, match="requires exact \\$0.00"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_ab, ledger_path=l_ab, attempt_id="att_ab12",
            requested_status="aborted_before_dispatch", observed_cost_usd=1e-13,
            expected_authority_code_sha256=auth_a, dispatch_confirmed_not_started=True,
        )
    assert tk_ab_path.exists() and l_ab.read_text(encoding="utf-8") == ledger_before_ab
    # (c) First abort with $0.00 but dispatch_confirmed_not_started=False (default) -> REFUSED!
    with pytest.raises(RuntimeError, match="dispatch_confirmed_not_started=True"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_ab, ledger_path=l_ab, attempt_id="att_ab12",
            requested_status="aborted_before_dispatch", observed_cost_usd=0.0,
            expected_authority_code_sha256=auth_a,
        )
    assert tk_ab_path.exists() and l_ab.read_text(encoding="utf-8") == ledger_before_ab
    # (d) Valid confirmed zero-dispatch abort succeeds & revokes ticket:
    r_ab12 = reconcile_with_owner_terminal_evidence(
        guard_root=g_ab, ledger_path=l_ab, attempt_id="att_ab12",
        requested_status="aborted_before_dispatch", observed_cost_usd=0.0,
        expected_authority_code_sha256=auth_a, dispatch_confirmed_not_started=True,
    )
    assert r_ab12["status"] == "aborted_before_dispatch" and r_ab12["reconciled_cost_usd"] == 0.0
    assert r_ab12["dispatch_confirmed_not_started"] is True and not tk_ab_path.exists()
    # (e) Replaying finalized abort with 1e-13 OR without dispatch_confirmed_not_started=True -> REFUSED!
    with pytest.raises(RuntimeError, match="idempotent only at exact \\$0.00"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_ab, ledger_path=l_ab, attempt_id="att_ab12",
            requested_status="aborted_before_dispatch", observed_cost_usd=1e-13,
            expected_authority_code_sha256=auth_a, dispatch_confirmed_not_started=True,
        )
    with pytest.raises(RuntimeError, match="dispatch_confirmed_not_started=True"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_ab, ledger_path=l_ab, attempt_id="att_ab12",
            requested_status="aborted_before_dispatch", observed_cost_usd=0.0,
            expected_authority_code_sha256=auth_a, dispatch_confirmed_not_started=False,
        )
    # (f) Corrupted aborted row missing dispatch_confirmed_not_started=True fails recovery!
    raw_ab = json.loads(l_ab.read_text(encoding="utf-8"))
    raw_ab["attempts"]["att_ab12"].pop("dispatch_confirmed_not_started")
    l_ab.write_text(json.dumps(raw_ab), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reserve_path_d_spend_slot(
            ledger_path=l_ab, guard_root=g_ab, attempt_id="att_ab_next",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.35, authority_code_sha256=auth_a,
        )

    # 3. S2-R12 P0-3: Post-run billing violation (even $0.00000001) OR post-run billing query error MUST keep
    #    compute completion distinct (`completed_ok`), retain conservative exposure, AND exit non-zero (HOLD)!
    now_ok = _dt.datetime(2026, 11, 25, 12, 0, 0, tzinfo=_dt.timezone.utc)
    now_post_ok = _dt.datetime(2026, 11, 25, 13, 5, 0, tzinfo=_dt.timezone.utc)
    rates_ok = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    sum_pre = {
        "metered_cost": "15.70", "billed_cost": "0E-8",
        "adjustments": {"credits": "-15.65", "plan_cost": "0E-8", "free_storage": "-0.04", "network_egress_allowance": "-0.01"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.64", "deployed_apps": "0.01"},
    }
    b_pre = parse_and_validate_modal_billing(sum_pre, rates_ok, platform_timeout_s=6840, now_utc=now_ok)
    sum_post_paid = {
        "metered_cost": "20.70", "billed_cost": "0.00000001",
        "adjustments": {"credits": "-20.65", "plan_cost": "0E-8", "free_storage": "-0.04", "network_egress_allowance": "-0.01"},
        "metered_cost_breakdown": {"ephemeral_apps": "20.64", "deployed_apps": "0.01"},
    }
    b_post_paid = parse_and_validate_modal_billing(
        sum_post_paid, rates_ok, platform_timeout_s=6840, now_utc=now_post_ok, enforce_free_credit_policy=False
    )
    res_paid: Dict[str, Any] = {
        "ok": True,
        "account_ledger_reconciliation": {"status": "completed_ok", "reconciled_cost_usd": 8.9536},
    }
    obs_paid = apply_post_run_billing_compliance(
        res_paid, billing_pre=b_pre, billing_post=b_post_paid, billing_error=None,
        observed_cost=4.50, auth_projected_max_usd=8.9536,
        app_id="ap-testpaid", run_started_utc="2026-11-25T12:05:00Z", run_finished_utc="2026-11-25T12:55:00Z",
        billing_report_rows=[{"object_id": "ap-testpaid", "interval_start": "2026-11-25T12:00:00", "cost": "5.00"}],
    )
    from decimal import Decimal as _Decimal
    assert obs_paid == _Decimal("8.9536")
    assert res_paid["account_ledger_reconciliation"]["status"] == "completed_ok"
    assert res_paid["billing_compliance_passed"] is False
    assert res_paid["billing_compliance_status"] == "hold_credit_only_policy_violation"
    assert _Decimal(res_paid["billing_post_run_nonzero_billed_alert"]) == _Decimal("0.00000001")
    with pytest.raises(SystemExit, match="BILLING COMPLIANCE HOLD"):
        assert_post_run_cli_success(
            res_paid, mode="path_d_pilot", requested_status="completed_ok",
            remote_exc=None, local_out=tmp_path / "paid_receipt.json",
        )
    # Post-run billing query exception -> preserves completed_ok, retains $8.9536, exits non-zero!
    res_berr: Dict[str, Any] = {
        "ok": True,
        "account_ledger_reconciliation": {"status": "completed_ok", "reconciled_cost_usd": 8.9536},
    }
    obs_berr = apply_post_run_billing_compliance(
        res_berr, billing_pre=b_pre, billing_post=None, billing_error="modal CLI network timeout",
        observed_cost=4.50, auth_projected_max_usd=8.9536,
    )
    assert obs_berr == _Decimal("8.9536")
    assert res_berr["account_ledger_reconciliation"]["status"] == "completed_ok"
    assert res_berr["billing_compliance_passed"] is False
    assert res_berr["billing_compliance_status"] == "hold_unverifiable_post_run_billing"
    with pytest.raises(SystemExit, match="BILLING COMPLIANCE HOLD"):
        assert_post_run_cli_success(
            res_berr, mode="path_d_pilot", requested_status="completed_ok",
            remote_exc=None, local_out=tmp_path / "berr_receipt.json",
        )
    # Clean zero-billed post-run snapshot WITH closed attempt-attributed report covering run window -> passes!
    sum_post_ok = {
        "metered_cost": "20.70", "billed_cost": "0E-8",
        "adjustments": {"credits": "-20.65", "plan_cost": "0E-8", "free_storage": "-0.04", "network_egress_allowance": "-0.01"},
        "metered_cost_breakdown": {"ephemeral_apps": "20.64", "deployed_apps": "0.01"},
    }
    b_post_ok = parse_and_validate_modal_billing(
        sum_post_ok, rates_ok, platform_timeout_s=6840, now_utc=now_post_ok, enforce_free_credit_policy=False
    )
    res_ok_bill: Dict[str, Any] = {
        "ok": True,
        "account_ledger_reconciliation": {
            "status": "completed_ok",
            "billing_status": "verified_zero_billed_attributed_credit_only",
            "billing_authority_verified": True,
            "reconciled_cost_usd": 8.9536,
        },
    }
    obs_ok = apply_post_run_billing_compliance(
        res_ok_bill, billing_pre=b_pre, billing_post=b_post_ok, billing_error=None,
        observed_cost=4.50, auth_projected_max_usd=8.9536,
        app_id="ap-testok", run_started_utc="2026-11-25T12:05:00Z", run_finished_utc="2026-11-25T12:55:00Z",
        billing_report_rows=[
            {"object_id": "ap-testok", "interval_start": "2026-11-25T12:00:00", "resource": "H100", "cost": "4.20"},
            {"object_id": "ap-testok", "interval_start": "2026-11-25T12:00:00", "resource": "CPU", "cost": "0.40"},
            {"object_id": "ap-testok", "interval_start": "2026-11-25T12:00:00", "resource": "Memory", "cost": "0.40"},
        ],
    )
    assert obs_ok == _Decimal("5.00") and res_ok_bill["billing_compliance_passed"] is True
    assert res_ok_bill["billing_compliance_status"] == "verified_zero_billed_attributed_credit_only"
    assert_post_run_cli_success(
        res_ok_bill, mode="path_d_pilot", requested_status="completed_ok",
        remote_exc=None, local_out=tmp_path / "ok_receipt.json",
    )

    # 4. S2-R12 P0-4: Cancellation arriving while worker waits for telemetry lock in `_mark_dispatched`
    #    MUST NOT invoke the opener, MUST NOT increment `_dispatched_calls`, and MUST emit zero records!
    tok = MockTestTokenizer()
    cli_lock = SGLangHTTPClient("http://127.0.0.1:9", tokenizer=tok, record_request_intervals=True)
    opener_calls: List[Any] = []
    entered_opener_build = threading.Event()

    class _FakeOpener:
        def open(self, req: Any, timeout: float = 1.0) -> Any:
            opener_calls.append(req)
            raise AssertionError("Opener MUST NOT be called when cancellation won before lock acquisition!")

    def _fake_build_opener(*_args: Any, **_kwargs: Any) -> _FakeOpener:
        entered_opener_build.set()
        return _FakeOpener()

    monkeypatch.setattr(_urllib_req, "build_opener", _fake_build_opener)
    can_ev_lock = threading.Event()
    lock_errs: List[BaseException] = []
    cli_lock._lock.acquire()
    try:
        def _w_lock() -> None:
            try:
                cli_lock.generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42, cancel_event=can_ev_lock)
            except BaseException as exc:
                lock_errs.append(exc)

        t_lock = threading.Thread(target=_w_lock)
        t_lock.start()
        assert entered_opener_build.wait(timeout=5.0)
        _time.sleep(0.05)  # Worker is now blocked waiting on `cli_lock._lock` inside `_mark_dispatched`!
        can_ev_lock.set()
    finally:
        cli_lock._lock.release()
    t_lock.join(timeout=5.0)
    monkeypatch.undo()
    assert len(lock_errs) == 1 and "cancelled before transport dispatch" in str(lock_errs[0])
    assert len(opener_calls) == 0
    assert cli_lock._dispatched_calls == 0
    assert cli_lock.pop_request_intervals() == ()

    # 5. S2-R12 P0-5: Generic infrastructure `TimeoutError` during Stage D expansion (with 4,000s left) MUST
    #    propagate as a failure (NOT `deadline_hit_mid_family`), whereas dedicated `AllocationDeadlineReached`
    #    truncates expansion cleanly!
    assert not issubclass(AllocationDeadlineReached, TimeoutError)

    def _fast_policy(in_ids: Tuple[int, ...], _sp: Dict[str, Any]) -> Tuple[str, int]:
        rendered = bytes(in_ids).decode("utf-8", errors="ignore")
        if "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1" in rendered:
            return "READY", 0
        if "Produce a concise factual working-memory summary" in rendered:
            return "SUMMARY: ok.", 0
        if rendered.count("<tool_response>") == 0:
            if "Scaffold Policy (Pre-Action State-Check" in rendered:
                return "<think>verify</think>\n```python\napi_set('status', 'done:' + TASK_ID)\nprint('SOLVED')\n```", 0
            return "<think>explore</think>\n```python\nprint('EXPLORE')\n```", 0
        return "<think>done</think>\nTASK_COMPLETE", 0

    real_append_jsonl = _h100_drv._append_jsonl
    # 5a: Inject `TimeoutError("checkpoint write timed out")` on first expansion family cell checkpoint!
    out_to_err = tmp_path / "r12_exp_timeout_fault"
    screen_done_seen = {"count": 0}

    def _fault_append(path: pathlib.Path, rec: Dict[str, Any]) -> None:
        if path.name == "stage_d_p1_cells.jsonl":
            screen_done_seen["count"] += 1
            if screen_done_seen["count"] > 72:  # 6 screen families * 3 tasks * 4 scaffolds = 72 P1 cells!
                raise TimeoutError("checkpoint write timed out")
        real_append_jsonl(path, rec)

    with _LocalMockSGLangServer(_fast_policy) as srv_to:
        monkeypatch.setattr(_h100_drv, "_append_jsonl", _fault_append)
        with pytest.raises(TimeoutError, match="checkpoint write timed out"):
            _run_path_d_pilot(
                model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_to.base_url,
                out_dir=out_to_err, num_workers=4, step_timeout_s=30.0, task_timeout_s=60.0,
                regime="A_same_oracle_deterministic", image_tag="test-local",
                deadline_epoch=_time.time() + 4000.0, anchor_phase1b_dir=None,
                amendment_id="S2-R1-PATH-D", pool_backend="local_sqlite", use_mock_tokenizer=True,
            )
        monkeypatch.setattr(_h100_drv, "_append_jsonl", real_append_jsonl)
        assert not (out_to_err / "stage_d_scaffold_screen.json").exists()
        assert not (out_to_err / "path_d_summary.json").exists()

        # 5b: Inject dedicated `AllocationDeadlineReached` on first expansion family -> graceful truncation!
        out_dl = tmp_path / "r12_exp_alloc_deadline"
        dl_seen = {"count": 0}

        def _dl_append(path: pathlib.Path, rec: Dict[str, Any]) -> None:
            if path.name == "stage_d_p1_cells.jsonl":
                dl_seen["count"] += 1
                if dl_seen["count"] > 72:
                    raise AllocationDeadlineReached("Absolute allocation deadline reached during expansion.")
            real_append_jsonl(path, rec)

        monkeypatch.setattr(_h100_drv, "_append_jsonl", _dl_append)
        summary_dl = _run_path_d_pilot(
            model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_to.base_url,
            out_dir=out_dl, num_workers=4, step_timeout_s=30.0, task_timeout_s=60.0,
            regime="A_same_oracle_deterministic", image_tag="test-local",
            deadline_epoch=_time.time() + 4000.0, anchor_phase1b_dir=None,
            amendment_id="S2-R1-PATH-D", pool_backend="local_sqlite", use_mock_tokenizer=True,
        )
        monkeypatch.setattr(_h100_drv, "_append_jsonl", real_append_jsonl)
        sd_dl = json.loads((out_dl / "stage_d_scaffold_screen.json").read_text(encoding="utf-8"))
        assert sd_dl["committed_families_count"] == 6
        assert sd_dl["aborted_partial_family"] is not None
        assert sd_dl["expansion_stop_reason"].startswith("deadline_hit_mid_family_")
        assert summary_dl["stage_e"]["status"] == "measured"

    # 6. S2-R12 Bonus P1: Outer `Phase2ReleaseAuthorization.__post_init__` MUST NOT echo invalid approved_split!
    with pytest.raises(ProtectedSplitComplianceError) as exc_p1:
        Phase2ReleaseAuthorization(
            approved_split="secret_split_token_999",
            phase1_dev_gate_passed=True,
            export_trajectories=False,
            dev_screen_manifest_sha256="a" * 64,
            harness_roster_sha256="b" * 64,
            selector_model_sha256="c" * 64,
            manifest_sha256="d" * 64,
        )
    assert "secret_split_token_999" not in str(exc_p1.value)
    assert "invalid split redacted" in str(exc_p1.value)


def test_s2_r13_regressions_ceiling_delta_attributed_billing_stored_cost_close_timeout_and_dual_output_ids(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as _dt
    from decimal import Decimal as _Decimal
    import queue as _queue
    import time as _time
    import gateaudit.appworld_pool as _awp
    from gateaudit.appworld_pool import WorldEvalResult, WorldTimingBreakdown
    from gateaudit.runner import Phase2ReleaseAuthorization
    from gateaudit.spend_guard import _apply_reconcile_locked

    auth_a = "c" * 64
    rates_ok = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    t_pre = _dt.datetime(2026, 11, 25, 12, 0, 0, tzinfo=_dt.timezone.utc)
    t_post = _dt.datetime(2026, 11, 25, 14, 5, 0, tzinfo=_dt.timezone.utc)

    # 1. S2-R13 P0-1: Exact Decimal delta ($15.00000000 -> $17.54644500 = $2.54644500) MUST round UP to $2.5465
    #    (NEVER down to $2.5464!) so subsequent Path D admission ($8.9536) exceeds $11.50 and is REFUSED!
    sum_pre_1 = {
        "metered_cost": "15.00000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-15.01000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.00000000", "deployed_apps": "0E-8"},
    }
    sum_post_1 = {
        "metered_cost": "17.54644500", "billed_cost": "0E-8",
        "adjustments": {"credits": "-17.55000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "17.54644500", "deployed_apps": "0E-8"},
    }
    b_pre_1 = parse_and_validate_modal_billing(sum_pre_1, rates_ok, platform_timeout_s=600, now_utc=t_pre)
    b_post_1 = parse_and_validate_modal_billing(
        sum_post_1, rates_ok, platform_timeout_s=600, now_utc=t_post, enforce_free_credit_policy=False
    )
    res_1: Dict[str, Any] = {"ok": True}
    obs_1_dec = apply_post_run_billing_compliance(
        res_1, billing_pre=b_pre_1, billing_post=b_post_1, billing_error=None,
        observed_cost="0.7854", auth_projected_max_usd="0.7854",
        app_id="ap-pf1", run_started_utc="2026-11-25T12:10:00Z", run_finished_utc="2026-11-25T12:20:00Z",
        billing_report_rows=[
            {"object_id": "ap-pf1", "interval_start": "2026-11-25T12:00:00", "resource": "H100", "cost": "2.14644500"},
            {"object_id": "ap-pf1", "interval_start": "2026-11-25T12:00:00", "resource": "CPU", "cost": "0.20000000"},
            {"object_id": "ap-pf1", "interval_start": "2026-11-25T12:00:00", "resource": "Memory", "cost": "0.20000000"},
        ],
    )
    assert obs_1_dec == _Decimal("2.54644500")
    assert _Decimal(res_1["billing_metered_delta_exact"]) == _Decimal("2.54644500")
    assert res_1["billing_metered_delta_usd"] == 2.5465  # Ceiling upward, NOT 2.5464!
    assert res_1["billing_compliance_passed"] is True

    g_cum = tmp_path / "r13_cum_boundary"
    l_cum = g_cum / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_cum, ledger_path=l_cum)
    t_cum_0 = _dt.datetime(2026, 11, 25, 12, 0, 0, tzinfo=_dt.timezone.utc)
    reserve_path_d_spend_slot(
        ledger_path=l_cum, guard_root=g_cum, attempt_id="att_pf1", mode="preflight",
        projected_max_usd=0.7854, remaining_free_credit_usd=14.99, authority_code_sha256=auth_a,
        now_utc=t_cum_0,
    )
    tk_pf1 = build_volume_admission_ticket(
        attempt_id="att_pf1", mode="preflight", max_allocation_minutes=10,
        platform_timeout_s=600, projected_max_usd=0.7854, ticket_token="tkpf1_" + "p" * 24,
        authority_code_sha256=auth_a, now_utc=t_cum_0,
    )
    (g_cum / "tickets").mkdir(parents=True, exist_ok=True)
    (g_cum / "tickets" / "att_pf1.json").write_text(json.dumps(tk_pf1), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_cum, attempt_id="att_pf1", expected_mode="preflight",
        expected_max_allocation_minutes=10, expected_ticket_token=tk_pf1["ticket_token"],
        ledger_path=l_cum, expected_authority_code_sha256=auth_a, now_epoch=t_cum_0.timestamp(),
    )
    write_volume_terminal_marker(g_cum, "att_pf1", {
        "attempt_id": "att_pf1", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T12:00:00Z", "terminal_utc": "2026-11-25T12:20:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 500_000_000_000, "pre_commit_container_s": 500.0, "fatal_error": None,
        "modal_app_id": "ap-att_pf1",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    rec_pf1 = reconcile_with_owner_terminal_evidence(
        guard_root=g_cum, ledger_path=l_cum, attempt_id="att_pf1",
        requested_status="completed_ok", observed_cost_usd=str(obs_1_dec), expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=_make_verified_billing_evidence(l_cum, "att_pf1", cost_str=str(obs_1_dec), guard_root=g_cum),
        now_utc=_dt.datetime(2026, 11, 25, 13, 1, 0, tzinfo=_dt.timezone.utc),
    )
    assert rec_pf1["reconciled_cost_usd"] == 2.5465
    assert _Decimal(rec_pf1["reconciled_cost_usd_exact"]) == _Decimal("2.54644500")
    # Now $2.5465 + $8.9536 = $11.5001 > $11.50 -> MUST REFUSE!
    with pytest.raises(RuntimeError, match="cumulative ceiling"):
        reserve_path_d_spend_slot(
            ledger_path=l_cum, guard_root=g_cum, attempt_id="att_pd_over", mode="path_d_pilot",
            projected_max_usd=8.9536, remaining_free_credit_usd=12.45, authority_code_sha256=auth_a,
            now_utc=_dt.datetime(2026, 11, 25, 13, 5, 0, tzinfo=_dt.timezone.utc),
        )

    # 2. S2-R13 P0-2: Unchanged OR unattributable post-run workspace snapshot MUST preserve `completed_ok`
    #    and full `$8.9536` reservation while returning Billing HOLD (non-zero CLI exit)!
    b_post_same = parse_and_validate_modal_billing(
        sum_pre_1, rates_ok, platform_timeout_s=6840, now_utc=t_post, enforce_free_credit_policy=False
    )
    res_unch: Dict[str, Any] = {
        "ok": True,
        "account_ledger_reconciliation": {"status": "completed_ok", "reconciled_cost_usd": 8.9536},
    }
    obs_unch = apply_post_run_billing_compliance(
        res_unch, billing_pre=b_pre_1, billing_post=b_post_same, billing_error=None,
        observed_cost=8.00, auth_projected_max_usd=8.9536,
        app_id="ap-unch", run_started_utc="2026-11-25T12:10:00Z", run_finished_utc="2026-11-25T13:50:00Z",
        billing_report_rows=[],
    )
    assert obs_unch == _Decimal("8.9536")
    assert res_unch["account_ledger_reconciliation"]["status"] == "completed_ok"
    assert res_unch["billing_compliance_passed"] is False
    assert res_unch["billing_compliance_status"] == "hold_unposted_or_unattributable_post_run_billing"
    with pytest.raises(SystemExit, match="BILLING COMPLIANCE HOLD"):
        assert_post_run_cli_success(
            res_unch, mode="path_d_pilot", requested_status="completed_ok",
            remote_exc=None, local_out=tmp_path / "unch_receipt.json",
        )
    # Also reject unattributable workspace-only delta (no matching app_id rows) AND partial-hour report!
    res_unattr: Dict[str, Any] = {
        "ok": True,
        "account_ledger_reconciliation": {"status": "completed_ok", "reconciled_cost_usd": 8.9536},
    }
    obs_unattr = apply_post_run_billing_compliance(
        res_unattr, billing_pre=b_pre_1, billing_post=b_post_1, billing_error=None,
        observed_cost=2.50, auth_projected_max_usd=8.9536,
        app_id="ap-missing", run_started_utc="2026-11-25T12:10:00Z", run_finished_utc="2026-11-25T13:15:00Z",
        billing_report_rows=[{"object_id": "ap-other-job", "interval_start": "2026-11-25T12:00:00", "cost": "2.54644500"}],
    )
    assert obs_unattr == _Decimal("8.9536") and res_unattr["billing_compliance_passed"] is False
    res_parthr: Dict[str, Any] = {
        "ok": True,
        "account_ledger_reconciliation": {"status": "completed_ok", "reconciled_cost_usd": 8.9536},
    }
    obs_parthr = apply_post_run_billing_compliance(
        res_parthr, billing_pre=b_pre_1, billing_post=b_post_1, billing_error=None,
        observed_cost=2.50, auth_projected_max_usd=8.9536,
        app_id="ap-part", run_started_utc="2026-11-25T12:10:00Z", run_finished_utc="2026-11-25T13:15:00Z",
        billing_report_rows=[{"object_id": "ap-part", "interval_start": "2026-11-25T12:00:00", "resource": "H100", "cost": "2.54644500"}],
    )
    assert obs_parthr == _Decimal("8.9536") and res_parthr["billing_compliance_passed"] is False
    assert "does not yet cover all UTC hours" in str(res_parthr["billing_compliance_reason"])

    # 3. S2-R13 P0-3: Contradictory stored cost ($1.25) on a `reserved` row MUST fail recovery AND abort
    #    BEFORE zeroing or unlinking the ticket (both through reconcile_with_owner_terminal_evidence & _apply_reconcile_locked)!
    g_sc = tmp_path / "r13_stored_cost_abort"
    l_sc = g_sc / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_sc, ledger_path=l_sc)
    reserve_path_d_spend_slot(
        ledger_path=l_sc, guard_root=g_sc, attempt_id="att_sc",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.32, authority_code_sha256=auth_a,
    )
    tk_sc = build_volume_admission_ticket(
        attempt_id="att_sc", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tksc_" + "r" * 24,
        authority_code_sha256=auth_a,
    )
    (g_sc / "tickets").mkdir(parents=True, exist_ok=True)
    tk_sc_path = g_sc / "tickets" / "att_sc.json"
    tk_sc_path.write_text(json.dumps(tk_sc), encoding="utf-8")
    raw_sc = json.loads(l_sc.read_text(encoding="utf-8"))
    raw_sc["attempts"]["att_sc"]["estimated_run_cost_usd"] = 1.25
    raw_sc["attempts"]["att_sc"]["reconciled_cost_usd"] = 1.25
    l_sc.write_text(json.dumps(raw_sc), encoding="utf-8")
    before_sc = l_sc.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_sc, ledger_path=l_sc, attempt_id="att_sc",
            requested_status="aborted_before_dispatch", observed_cost_usd=0.0,
            expected_authority_code_sha256=auth_a, dispatch_confirmed_not_started=True,
        )
    assert tk_sc_path.exists() and l_sc.read_text(encoding="utf-8") == before_sc
    # Defense-in-depth direct in-memory _apply_reconcile_locked check:
    with pytest.raises(RuntimeError, match="RECONCILE REFUSED"):
        _apply_reconcile_locked(
            ledger_path=l_sc, ledger=raw_sc, attempt_id="att_sc", status="aborted_before_dispatch",
            req_cost=0.0, note="", guard_root=g_sc, dispatch_confirmed_not_started=True,
        )
    assert tk_sc_path.exists() and l_sc.read_text(encoding="utf-8") == before_sc

    # 4. S2-R13 P0-4: `active_world.close()` raising TimeoutError MUST set worker_dirty=True AND return
    #    non-OK `backend_timeout` with `tgc_pass=None` (NEVER status="ok", tgc_pass=1!), AND fail Stage D expansion!
    orig_close = _awp.LocalSQLiteWorld.close

    def _timeout_close(self_w: Any) -> None:
        orig_close(self_w)
        raise TimeoutError("simulated close() hang")

    monkeypatch.setattr(_awp.LocalSQLiteWorld, "close", _timeout_close)
    req_q: Any = _queue.Queue()
    resp_q: Any = _queue.Queue()
    fix_dir = tmp_path / "r13_wrk_fix"
    wrk_dir = tmp_path / "r13_wrk_work"
    fix_dir.mkdir(parents=True, exist_ok=True)
    wrk_dir.mkdir(parents=True, exist_ok=True)
    t_wrk = threading.Thread(
        target=_awp._worker_main,
        args=(req_q, resp_q, "local_sqlite", str(fix_dir), str(wrk_dir), None, 1),
        daemon=True,
    )
    t_wrk.start()
    try:
        m_warm = resp_q.get(timeout=10.0)
        assert m_warm["type"] == "boot_warmup"
        ready = resp_q.get(timeout=10.0)
        assert ready["type"] == "ready"
        req_q.put({
            "cmd": "open_session", "req_id": 1, "task_id": "dev_fam_000_1", "experiment_name": "exp_close_to",
        })
        m_st = resp_q.get(timeout=10.0)
        assert m_st["type"] == "session_opened" and m_st["error"] is None
        req_q.put({
            "cmd": "step_session", "req_id": 2, "task_id": "dev_fam_000_1", "experiment_name": "exp_close_to",
            "code": "api_set('status', 'done:' + TASK_ID)",
        })
        m_step = resp_q.get(timeout=10.0)
        assert m_step["type"] == "step_result"
        req_q.put({
            "cmd": "eval_and_close_session", "req_id": 3, "task_id": "dev_fam_000_1", "experiment_name": "exp_close_to",
        })
        m_ev = resp_q.get(timeout=10.0)
        assert m_ev["type"] == "eval_result"
        assert m_ev["worker_dirty"] is True
        assert m_ev["tgc_pass"] is None
        assert m_ev["digest"] == "" and m_ev["digest_kind"] == "none"
        assert m_ev["backend_timed_out"] is True
        assert m_ev["error"] is not None and "cleanup_close_timeout" in m_ev["error"]
    finally:
        req_q.put({"cmd": "shutdown"})
        t_wrk.join(timeout=5.0)
        monkeypatch.setattr(_awp.LocalSQLiteWorld, "close", orig_close)

    # Also verify a close-timeout cell during Stage D expansion fails the pilot with NO path_d_summary.json!
    def _fast_policy_13(in_ids: Tuple[int, ...], _sp: Dict[str, Any]) -> Tuple[str, int]:
        rendered = bytes(in_ids).decode("utf-8", errors="ignore")
        if "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1" in rendered:
            return "READY", 0
        if "Produce a concise factual working-memory summary" in rendered:
            return "SUMMARY: ok.", 0
        if rendered.count("<tool_response>") == 0:
            if "Scaffold Policy (Pre-Action State-Check" in rendered:
                return "<think>verify</think>\n```python\napi_set('status', 'done:' + TASK_ID)\nprint('SOLVED')\n```", 0
            return "<think>explore</think>\n```python\nprint('EXPLORE')\n```", 0
        return "<think>done</think>\nTASK_COMPLETE", 0

    orig_run_interactive = IsolatedAppWorldPool.run_interactive_session

    def _inject_exp_close_to(self_p: IsolatedAppWorldPool, *args: Any, **kwargs: Any) -> WorldEvalResult:
        exp_name = kwargs.get("experiment_name") or (args[2] if len(args) > 2 else "")
        tid_arg = kwargs.get("task_id") or (args[1] if len(args) > 1 else "t")
        if isinstance(exp_name, str) and "sd_exp_" in exp_name:
            return WorldEvalResult(
                task_id=str(tid_arg), experiment_name=exp_name, status="backend_timeout",
                tgc_pass=None, collateral_intact=None, digest="", digest_kind="none",
                attempted_steps=1, completed_steps=1, recoverable_step_errors=(),
                timed_out=True, error="cleanup_close_timeout:\nTimeoutError: simulated close() hang",
                timing=WorldTimingBreakdown(0.1, 0.1, 0.1, 0.1, None, 0.4), worker_pid=1,
            )
        return orig_run_interactive(self_p, *args, **kwargs)

    out_close_exp = tmp_path / "r13_exp_close_timeout"
    with _LocalMockSGLangServer(_fast_policy_13) as srv_cl:
        monkeypatch.setattr(IsolatedAppWorldPool, "run_interactive_session", _inject_exp_close_to)
        with pytest.raises(RuntimeError, match="non-OK cell"):
            _run_path_d_pilot(
                model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_cl.base_url,
                out_dir=out_close_exp, num_workers=4, step_timeout_s=30.0, task_timeout_s=60.0,
                regime="A_same_oracle_deterministic", image_tag="test-local",
                deadline_epoch=_time.time() + 4000.0, anchor_phase1b_dir=None,
                amendment_id="S2-R1-PATH-D", pool_backend="local_sqlite", use_mock_tokenizer=True,
            )
        monkeypatch.setattr(IsolatedAppWorldPool, "run_interactive_session", orig_run_interactive)
    assert not (out_close_exp / "stage_d_scaffold_screen.json").exists()
    assert not (out_close_exp / "path_d_summary.json").exists()

    # 5. S2-R13 P0-5: Contradictory top-level `output_ids=[97]` vs `meta_info.output_ids=[151936]` MUST be
    #    rejected BEFORE recording any successful request!
    tok = MockTestTokenizer()
    contradictory_body = json.dumps({
        "text": "a",
        "output_ids": [97],
        "meta_info": {
            "output_ids": [151936],
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "cached_tokens": 0,
            "finish_reason": {"type": "stop"},
        },
    })
    with _LocalMockSGLangServer(lambda _i, _s: ("a", 0), raw_generate_body=contradictory_body) as srv_dual:
        cli_dual = SGLangHTTPClient(srv_dual.base_url, tokenizer=tok)
        with pytest.raises(ValueError, match="contradictory top-level output_ids vs meta_info.output_ids"):
            cli_dual.generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
        assert cli_dual._total_calls == 0

    matching_body = json.dumps({
        "text": "a",
        "output_ids": [97],
        "meta_info": {
            "output_ids": [97],
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "cached_tokens": 0,
            "finish_reason": {"type": "stop"},
        },
    })
    with _LocalMockSGLangServer(lambda _i, _s: ("a", 0), raw_generate_body=matching_body) as srv_match:
        cli_match = SGLangHTTPClient(srv_match.base_url, tokenizer=tok)
        resp_m = cli_match.generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
        assert resp_m.completion_token_ids == (97,) and cli_match._total_calls == 1

    # 6. S2-R13 Dimension 5: Actual-roster binding on run_sealed_cohort_policy + protected descriptor/alias redaction!
    prot_tasks = make_synthetic_appworld_split("test_normal")[:3]
    full_h = make_default_full_harnesses(max_steps=4)
    p1_h = make_default_p1_harnesses(max_steps=2)
    forged_auth = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="a" * 64,
        harness_roster_sha256="b" * 64,
        selector_model_sha256="c" * 64,
    )
    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv_p5:
        cli_p5 = SGLangHTTPClient(srv_p5.base_url, tokenizer=tok)
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as pool_p5:
            be_p5 = SGLangAppWorldBackend(
                pool=pool_p5, tokenizer=tok, llm_client=cli_p5, full_harnesses=full_h, p1_harnesses=p1_h,
                phase2_auth=forged_auth,
            )
            with pytest.raises(ProtectedSplitComplianceError, match="backend's actual harness roster"):
                run_sealed_cohort_policy(
                    "tn_forged_roster", prot_tasks, 4, [0, 1, 2, 3], "A_same_oracle_deterministic",
                    "fixed_full_no_proxy", be_p5, harness_roster_sha256="b" * 64,
                    blind_release_mode=True, release_authorization=forged_auth,
                )
            # Incomplete protected family & smuggled family_id alias MUST NOT echo protected family_id!
            prot_fam = prot_tasks[0].family_id
            with pytest.raises(ValueError) as exc_inc:
                run_sealed_cohort_policy(
                    "tn_incomplete", prot_tasks[:2], 4, [0, 1, 2, 3], "A_same_oracle_deterministic",
                    "fixed_full_no_proxy", be_p5, harness_roster_sha256=compute_harness_roster_sha256(full_h),
                    blind_release_mode=True, release_authorization=forged_auth,
                )
            assert prot_fam not in str(exc_inc.value) and "redacted" in str(exc_inc.value)
            with pytest.raises(ProtectedSplitComplianceError) as exc_al:
                run_sealed_cohort_policy(
                    f"bad_{prot_fam}", prot_tasks, 4, [0, 1, 2, 3], "A_same_oracle_deterministic",
                    "fixed_full_no_proxy", be_p5, harness_roster_sha256=compute_harness_roster_sha256(full_h),
                    blind_release_mode=True, release_authorization=forged_auth,
                )
            assert prot_fam not in str(exc_al.value) and "redacted" in str(exc_al.value)


def test_s2_r14_regressions_complete_billing_overspend_hold_oracle_overlap_null_outputs_and_redaction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as _dt
    from decimal import Decimal as _Decimal
    import time as _time
    import scripts.h100_driver as _h100_drv
    from gateaudit.appworld_pool import TaskDescriptor, _validate_task_descriptors
    from gateaudit.runner import Phase2ReleaseAuthorization

    auth_a = "e" * 64
    rates_ok = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    t_pre = _dt.datetime(2026, 11, 25, 16, 0, 0, tzinfo=_dt.timezone.utc)
    t_post_closed = _dt.datetime(2026, 11, 25, 18, 5, 0, tzinfo=_dt.timezone.utc)
    t_post_open = _dt.datetime(2026, 11, 25, 17, 55, 0, tzinfo=_dt.timezone.utc)

    sum_pre = {
        "metered_cost": "15.00000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-15.00000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.00000000", "deployed_apps": "0E-8"},
    }
    b_pre = parse_and_validate_modal_billing(sum_pre, rates_ok, platform_timeout_s=6840, now_utc=t_pre)
    sum_post_443 = {
        "metered_cost": "19.42533852", "billed_cost": "0E-8",
        "adjustments": {"credits": "-19.43000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "19.42533852", "deployed_apps": "0E-8"},
    }
    b_post_closed = parse_and_validate_modal_billing(
        sum_post_443, rates_ok, platform_timeout_s=6840, now_utc=t_post_closed, enforce_free_credit_policy=False
    )
    b_post_open = parse_and_validate_modal_billing(
        sum_post_443, rates_ok, platform_timeout_s=6840, now_utc=t_post_open, enforce_free_credit_policy=False
    )

    # 1a. S2-R14 P0-1a: H100-only rows (omitting CPU & Memory!) MUST return HOLD, never verified!
    res_h100_only: Dict[str, Any] = {"ok": True}
    obs_h100_only = apply_post_run_billing_compliance(
        res_h100_only, billing_pre=b_pre, billing_post=b_post_closed, billing_error=None,
        observed_cost="4.4231", auth_projected_max_usd="8.9536",
        app_id="ap-hist", run_started_utc="2026-11-25T16:40:00Z", run_finished_utc="2026-11-25T17:36:20Z",
        billing_report_rows=[
            {"object_id": "ap-hist", "interval_start": "2026-11-25T16:00:00", "resource": "H100", "cost": "1.25961193"},
            {"object_id": "ap-hist", "interval_start": "2026-11-25T17:00:00", "resource": "H100", "cost": "2.44963248"},
        ],
    )
    assert obs_h100_only == _Decimal("8.9536")
    assert res_h100_only["billing_compliance_passed"] is False
    assert res_h100_only["billing_compliance_status"] == "hold_unposted_or_unattributable_post_run_billing"
    assert "CPU" in str(res_h100_only["billing_compliance_reason"])

    # 1b. S2-R14 P0-1b: Still-open hour (`post_dt=17:55Z < 18:00Z`) even WITH H100+CPU+Memory rows MUST return HOLD!
    full_hist_rows = [
        {"object_id": "ap-hist", "interval_start": "2026-11-25T16:00:00", "resource": "H100", "cost": "1.25961193"},
        {"object_id": "ap-hist", "interval_start": "2026-11-25T16:00:00", "resource": "CPU", "cost": "0.12083059"},
        {"object_id": "ap-hist", "interval_start": "2026-11-25T16:00:00", "resource": "Memory", "cost": "0.12245341"},
        {"object_id": "ap-hist", "interval_start": "2026-11-25T17:00:00", "resource": "H100", "cost": "2.44963248"},
        {"object_id": "ap-hist", "interval_start": "2026-11-25T17:00:00", "resource": "CPU", "cost": "0.23466859"},
        {"object_id": "ap-hist", "interval_start": "2026-11-25T17:00:00", "resource": "Memory", "cost": "0.23814149"},
    ]
    res_open_hr: Dict[str, Any] = {"ok": True}
    apply_post_run_billing_compliance(
        res_open_hr, billing_pre=b_pre, billing_post=b_post_open, billing_error=None,
        observed_cost="4.4231", auth_projected_max_usd="8.9536",
        app_id="ap-hist", run_started_utc="2026-11-25T16:40:00Z", run_finished_utc="2026-11-25T17:36:20Z",
        billing_report_rows=full_hist_rows,
    )
    assert res_open_hr["billing_compliance_passed"] is False
    assert "still open" in str(res_open_hr["billing_compliance_reason"])

    # Closed hour + all 3 resources in every hour + cost >= container duration cost -> PASS!
    res_full_ok: Dict[str, Any] = {"ok": True}
    obs_full_ok = apply_post_run_billing_compliance(
        res_full_ok, billing_pre=b_pre, billing_post=b_post_closed, billing_error=None,
        observed_cost="4.4231", auth_projected_max_usd="8.9536",
        app_id="ap-hist", run_started_utc="2026-11-25T16:40:00Z", run_finished_utc="2026-11-25T17:36:20Z",
        billing_report_rows=full_hist_rows,
    )
    assert res_full_ok["billing_compliance_passed"] is True
    assert res_full_ok["billing_attributed_app_cost_exact"] == "4.42533849"
    assert obs_full_ok == _Decimal("4.43000000")

    # 2a. S2-R14 P0-2a: Valid $11 workspace delta ($15 -> $26) followed by malformed `interval_start` MUST
    #     return $11 (NEVER drop back down to $8.9536!) while holding!
    sum_post_26 = {
        "metered_cost": "26.00000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-26.00000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "26.00000000", "deployed_apps": "0E-8"},
    }
    b_post_26 = parse_and_validate_modal_billing(
        sum_post_26, rates_ok, platform_timeout_s=6840, now_utc=t_post_closed, enforce_free_credit_policy=False
    )
    res_malformed: Dict[str, Any] = {"ok": True}
    obs_malf = apply_post_run_billing_compliance(
        res_malformed, billing_pre=b_pre, billing_post=b_post_26, billing_error=None,
        observed_cost="4.50", auth_projected_max_usd="8.9536",
        app_id="ap-malf", run_started_utc="2026-11-25T16:10:00Z", run_finished_utc="2026-11-25T16:50:00Z",
        billing_report_rows=[{"object_id": "ap-malf", "interval_start": "NOT-A-DATE", "resource": "H100", "cost": "11.00"}],
    )
    assert obs_malf == _Decimal("11.00000000")
    assert res_malformed["billing_compliance_passed"] is False
    assert res_malformed["billing_compliance_status"] == "hold_unverifiable_post_run_billing"

    # 2b. S2-R14 P0-2b: Fully credit-offset, closed-hour $12.01 posting (> $11.50 ceiling!) MUST record actual
    #     $12.01 (NOT clamped!) and trigger BUDGET CEILING HOLD on both evaluator and CLI!
    sum_post_2701 = {
        "metered_cost": "27.01000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-27.01000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "27.01000000", "deployed_apps": "0E-8"},
    }
    b_post_2701 = parse_and_validate_modal_billing(
        sum_post_2701, rates_ok, platform_timeout_s=6840, now_utc=t_post_closed, enforce_free_credit_policy=False
    )
    res_over12: Dict[str, Any] = {
        "ok": True,
        "account_ledger_reconciliation": {"status": "completed_ok", "reconciled_cost_usd": 12.01, "cumulative_budget_exceeded": True},
    }
    obs_over12 = apply_post_run_billing_compliance(
        res_over12, billing_pre=b_pre, billing_post=b_post_2701, billing_error=None,
        observed_cost="8.95", auth_projected_max_usd="8.9536",
        app_id="ap-over12", run_started_utc="2026-11-25T16:10:00Z", run_finished_utc="2026-11-25T16:50:00Z",
        billing_report_rows=[
            {"object_id": "ap-over12", "interval_start": "2026-11-25T16:00:00", "resource": "H100", "cost": "10.01"},
            {"object_id": "ap-over12", "interval_start": "2026-11-25T16:00:00", "resource": "CPU", "cost": "1.00"},
            {"object_id": "ap-over12", "interval_start": "2026-11-25T16:00:00", "resource": "Memory", "cost": "1.00"},
        ],
    )
    assert obs_over12 == _Decimal("12.01000000")
    assert res_over12["budget_ceiling_exceeded"] is True
    assert res_over12["billing_compliance_passed"] is False
    assert res_over12["billing_compliance_status"] == "hold_cumulative_budget_ceiling_exceeded"
    with pytest.raises(SystemExit, match="BUDGET CEILING HOLD"):
        assert_post_run_cli_success(
            res_over12, mode="path_d_pilot", requested_status="completed_ok",
            remote_exc=None, local_out=tmp_path / "over12.json",
        )

    # 3. S2-R14 P0-3: Prior `completed_ok` preflight ($0.7854) with unresolved billing HOLD MUST BLOCK
    #    subsequent Path D admission in the authority even when remaining_free_credit=$9.00!
    g_bh = tmp_path / "r14_billing_hold_blocks"
    l_bh = g_bh / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_bh, ledger_path=l_bh)
    t_bh_0 = _dt.datetime(2026, 11, 25, 16, 0, 0, tzinfo=_dt.timezone.utc)
    reserve_path_d_spend_slot(
        ledger_path=l_bh, guard_root=g_bh, attempt_id="att_pf_hold", mode="preflight",
        projected_max_usd=0.7854, remaining_free_credit_usd=9.7854, authority_code_sha256=auth_a,
        now_utc=t_bh_0,
    )
    tk_bh = build_volume_admission_ticket(
        attempt_id="att_pf_hold", mode="preflight", max_allocation_minutes=10,
        platform_timeout_s=600, projected_max_usd=0.7854, ticket_token="tkbh_" + "h" * 24,
        authority_code_sha256=auth_a, now_utc=t_bh_0,
    )
    (g_bh / "tickets").mkdir(parents=True, exist_ok=True)
    (g_bh / "tickets" / "att_pf_hold.json").write_text(json.dumps(tk_bh), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_bh, attempt_id="att_pf_hold", expected_mode="preflight",
        expected_max_allocation_minutes=10, expected_ticket_token=tk_bh["ticket_token"],
        ledger_path=l_bh, expected_authority_code_sha256=auth_a, now_epoch=t_bh_0.timestamp(),
    )
    # Verify claim record independently commits platform_timeout_s & projected_max_usd (P1 #2)!
    cl_bh = json.loads((g_bh / "claimed" / "att_pf_hold.claim.json").read_text(encoding="utf-8"))
    assert cl_bh["platform_timeout_s"] == 600 and cl_bh["projected_max_usd"] == 0.7854
    write_volume_terminal_marker(g_bh, "att_pf_hold", {
        "attempt_id": "att_pf_hold", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T16:00:00Z", "terminal_utc": "2026-11-25T16:08:20Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 500_000_000_000, "pre_commit_container_s": 500.0, "fatal_error": None,
        "modal_app_id": "ap-att_pf_hold",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    rec_bh = reconcile_with_owner_terminal_evidence(
        guard_root=g_bh, ledger_path=l_bh, attempt_id="att_pf_hold",
        requested_status="completed_ok", observed_cost_usd="0.7854", expected_authority_code_sha256=auth_a,
        billing_status="hold_unposted_or_unattributable_post_run_billing",
        now_utc=_dt.datetime(2026, 11, 25, 16, 16, 0, tzinfo=_dt.timezone.utc),
    )
    assert rec_bh["status"] == "completed_ok"
    assert rec_bh["billing_status"] == "hold_unposted_or_unattributable_post_run_billing"
    # Attempting next launch MUST be refused while billing HOLD is unresolved!
    with pytest.raises(RuntimeError, match="billing:hold_unposted_or_unattributable_post_run_billing"):
        reserve_path_d_spend_slot(
            ledger_path=l_bh, guard_root=g_bh, attempt_id="att_pd_blocked", mode="path_d_pilot",
            projected_max_usd=8.9536, remaining_free_credit_usd=9.00, authority_code_sha256=auth_a,
            now_utc=_dt.datetime(2026, 11, 25, 16, 20, 0, tzinfo=_dt.timezone.utc),
        )
    # Explicitly clearing the unposted hold via authority-verified billing evidence replay allows subsequent admission:
    rec_cleared = reconcile_with_owner_terminal_evidence(
        guard_root=g_bh, ledger_path=l_bh, attempt_id="att_pf_hold",
        requested_status="completed_ok", observed_cost_usd="0.7854", expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=_make_verified_billing_evidence(l_bh, "att_pf_hold", cost_str="0.7854", guard_root=g_bh),
        now_utc=_dt.datetime(2026, 11, 25, 17, 1, 0, tzinfo=_dt.timezone.utc),
    )
    assert rec_cleared["billing_status"] == "verified_zero_billed_attributed_credit_only"
    assert rec_cleared["billing_authority_verified"] is True
    reserve_path_d_spend_slot(
        ledger_path=l_bh, guard_root=g_bh, attempt_id="att_pd_ok", mode="path_d_pilot",
        projected_max_usd=8.9536, remaining_free_credit_usd=9.00, authority_code_sha256=auth_a,
        now_utc=_dt.datetime(2026, 11, 25, 17, 5, 0, tzinfo=_dt.timezone.utc),
    )

    # 4. S2-R14 P0-4: Contradictory completed overlapping Full S0 cell during Stage D3 EXPANSION + later sibling
    #    hitting AllocationDeadlineReached MUST raise FIXED-ORACLE CONTRADICTION (no successful summary)!
    flip_state = {"seen_s0_full_exp": 0}
    synth_fams = sorted({t.family_id for t in make_synthetic_appworld_split("dev")})
    ranked_synth = _h100_drv.rank_path_d_families(synth_fams)
    exp0_fam = ranked_synth[6]  # First expansion family (mirror of `23cf851` in real AppWorld!)

    def _fast_policy_14(in_ids: Tuple[int, ...], _sp: Dict[str, Any]) -> Tuple[str, int]:
        rendered = bytes(in_ids).decode("utf-8", errors="ignore")
        if "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1" in rendered:
            return "READY", 0
        if "Produce a concise factual working-memory summary" in rendered:
            return "SUMMARY: ok.", 0
        if rendered.count("<tool_response>") == 0:
            if "Scaffold Policy (Pre-Action State-Check" in rendered:
                return "<think>verify</think>\n```python\napi_set('status', 'done:' + TASK_ID)\nprint('SOLVED')\n```", 0
            return "<think>explore</think>\n```python\nprint('EXPLORE')\n```", 0
        return "<think>done</think>\nTASK_COMPLETE", 0

    orig_run_cell = _h100_drv.run_single_live_cell

    def _contradict_exp_then_deadline(*args: Any, **kwargs: Any) -> Any:
        exp_pref = str(kwargs.get("experiment_prefix", ""))
        if exp_pref.startswith(f"sd_exp_{exp0_fam}_full_"):
            if exp_pref.endswith("_c0"):
                flip_state["seen_s0_full_exp"] += 1
                tr_orig = orig_run_cell(*args, **kwargs)
                from dataclasses import replace as _dc_replace
                flipped_ev = _dc_replace(tr_orig.eval_result, tgc_pass=(1 - int(tr_orig.eval_result.tgc_pass)))
                return _dc_replace(tr_orig, eval_result=flipped_ev)
            if flip_state["seen_s0_full_exp"] >= 1:
                raise AllocationDeadlineReached("Simulated deadline after contradictory Full S0 overlap in expansion.")
        return orig_run_cell(*args, **kwargs)

    out_contra = tmp_path / "r14_oracle_contradiction_plus_deadline"
    with _LocalMockSGLangServer(_fast_policy_14) as srv_c14:
        monkeypatch.setattr(_h100_drv, "PATH_D_FORK_CONTROL_FAMILIES", (ranked_synth[0], exp0_fam))
        monkeypatch.setattr(_h100_drv, "run_single_live_cell", _contradict_exp_then_deadline)
        with pytest.raises(RuntimeError, match="FIXED-ORACLE CONTRADICTION"):
            _run_path_d_pilot(
                model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_c14.base_url,
                out_dir=out_contra, num_workers=4, step_timeout_s=30.0, task_timeout_s=60.0,
                regime="A_same_oracle_deterministic", image_tag="test-local",
                deadline_epoch=_time.time() + 4000.0, anchor_phase1b_dir=None,
                amendment_id="S2-R1-PATH-D", pool_backend="local_sqlite", use_mock_tokenizer=True,
            )
        monkeypatch.setattr(_h100_drv, "run_single_live_cell", orig_run_cell)
        monkeypatch.undo()
    assert flip_state["seen_s0_full_exp"] >= 1
    assert not (out_contra / "stage_d_scaffold_screen.json").exists()
    assert not (out_contra / "path_d_summary.json").exists()

    # 5. S2-R14 P0-5: Explicit JSON `null` (or non-list `""`/`{}`) in EITHER top-level `output_ids` OR
    #    `meta_info.output_ids` MUST raise ValueError BEFORE recording any successful request (`_total_calls == 0`)!
    tok = MockTestTokenizer()
    for body_null in (
        json.dumps({
            "text": "a", "output_ids": None,
            "meta_info": {"output_ids": [97], "prompt_tokens": 2, "completion_tokens": 1, "cached_tokens": 0, "finish_reason": {"type": "stop"}},
        }),
        json.dumps({
            "text": "a", "output_ids": [97],
            "meta_info": {"output_ids": None, "prompt_tokens": 2, "completion_tokens": 1, "cached_tokens": 0, "finish_reason": {"type": "stop"}},
        }),
        json.dumps({
            "text": "a", "output_ids": "",
            "meta_info": {"output_ids": [97], "prompt_tokens": 2, "completion_tokens": 1, "cached_tokens": 0, "finish_reason": {"type": "stop"}},
        }),
        json.dumps({
            "text": "a", "output_ids": [97],
            "meta_info": {"output_ids": {}, "prompt_tokens": 2, "completion_tokens": 1, "cached_tokens": 0, "finish_reason": {"type": "stop"}},
        }),
    ):
        with _LocalMockSGLangServer(lambda _i, _s: ("a", 0), raw_generate_body=body_null) as srv_null:
            cli_null = SGLangHTTPClient(srv_null.base_url, tokenizer=tok)
            with pytest.raises(ValueError):
                cli_null.generate_from_token_ids((65, 66), "AB", 32, 0.0, 1.0, 42)
            assert cli_null._total_calls == 0

    # 6. S2-R14 P1 #1 & #2: Redacted malformed protected descriptor & invalid split (using keyword args!),
    #    dev-split actual-roster binding, calendar-invalid bootstrap timestamp `2026-99-99T99:99:99Z`, and claim-exposure tampering!
    bad_prot_desc = TaskDescriptor(
        task_id="secret_fam/1", family_id="secret_fam/x", split="test_normal", variant_index=1
    )
    with pytest.raises(ValueError) as exc_pd:
        _validate_task_descriptors([bad_prot_desc])
    assert "secret_fam" not in str(exc_pd.value) and "redacted" in str(exc_pd.value)
    bad_split_desc = TaskDescriptor(
        task_id="fam_1", family_id="fam", split="secret_unknown_split_999", variant_index=1
    )
    with pytest.raises(ValueError) as exc_bs:
        _validate_task_descriptors([bad_split_desc])
    assert "secret_unknown_split_999" not in str(exc_bs.value) and "redacted" in str(exc_bs.value)

    # Dev-split actual-roster mismatch MUST fail in `run_sealed_cohort_policy` (S2-R14 P1 #1)!
    with _LocalMockSGLangServer(lambda _i, _s: ("```python\nprint('ok')\n```", 0)) as srv_rb:
        cli_rb = SGLangHTTPClient(srv_rb.base_url, tokenizer=tok)
        h_full_rb = make_default_full_harnesses()
        h_p1_rb = make_default_p1_harnesses()
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as pool_rb:
            be_rb = SGLangAppWorldBackend(
                pool=pool_rb,
                tokenizer=tok,
                llm_client=cli_rb,
                full_harnesses=h_full_rb,
                p1_harnesses=h_p1_rb,
            )
            dev_tasks_rb = make_synthetic_appworld_split("dev")[:3]
            with pytest.raises(ValueError, match="harness roster"):
                run_sealed_cohort_policy(
                    cohort_id="cohort_dev_rb",
                    tasks=dev_tasks_rb,
                    M=len(h_full_rb),
                    tie_ranks=tuple(range(len(h_full_rb))),
                    regime="A_same_oracle_deterministic",
                    policy_arm="fixed_full_no_proxy",
                    backend=be_rb,
                    harness_roster_sha256="d" * 64,
                    blind_release_mode=False,
                )

    # Calendar-invalid bootstrap timestamp MUST fail recovery!
    g_cal = tmp_path / "r14_bad_cal"
    g_cal.mkdir()
    l_cal = g_cal / "ledger.json"
    l_cal.write_text(json.dumps({
        "version": "gateaudit_spend_ledger_v2",
        "bootstrapped_utc": "2026-99-99T99:99:99Z",
        "cumulative_ceiling_usd": 11.50,
        "attempts": {},
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reserve_path_d_spend_slot(
            ledger_path=l_cal, guard_root=g_cal, attempt_id="att_cal",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.0, authority_code_sha256=auth_a,
        )
    # Tampering `.claim.json` projected_max_usd MUST fail recovery!
    cl_path_bh = g_bh / "claimed" / "att_pf_hold.claim.json"
    cl_tampered = json.loads(cl_path_bh.read_text(encoding="utf-8"))
    cl_tampered["projected_max_usd"] = 0.01
    cl_path_bh.write_text(json.dumps(cl_tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        reserve_path_d_spend_slot(
            ledger_path=l_bh, guard_root=g_bh, attempt_id="att_after_tamper_cl",
            projected_max_usd=8.9536, remaining_free_credit_usd=14.0, authority_code_sha256=auth_a,
        )


def test_s2_r15_regressions_independent_billing_two_totals_hard_hold_backend_io_and_roster(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exhaustive regressions for S2-R15 P0-1..P0-4 and P1 #1-#2:
      1. Failed summary query MUST STILL scan valid same-app report rows (retaining $14 > $11.50 ceiling!),
         failed report query MUST STILL retain workspace summary delta ($12.01 > $11.50), and a malformed
         optional `ephemeral_apps` field MUST NOT discard already-valid workspace deltas ($11.00)!
      2. Unrelated charges (next-hour charges OR Network Egress in run hour) MUST NEVER satisfy the
         allocated-compute (`H100 + CPU + Memory` in required UTC hours) duration floor, while still being
         retained in `total_app_cost` for conservative spend accounting!
      3. Established hard credit-policy violation (`billed_cost="0.01"`) MUST NOT be downgraded to
         `hold_unverifiable_post_run_billing` by a later malformed report timestamp, AND recovering an
         `unverified_stop` row with a prior hard policy hold MUST REFUSE clearing to verified billing!
      4. Identical exact replay (`"8.95361"` stored upward as `8.9537`) MUST succeed idempotently while
         lower `"8.95360"` fails closed!
      5. Backend execution `OSError` escaping `active_world.execute()` MUST immediately abort the session
         with `status="worker_error"`, `tgc_pass=None`, `digest=""`, respawn the worker PID, and propagate
         past Stage D with ZERO accepted checkpoint record!
      6. Scored/measured backends omitting `harness_roster_sha256` MUST fail closed in BOTH
         `run_sealed_cohort_policy` AND `run_same_matrix_residency_intervention`, and public split validators
         (`verify_split_counts`, `_validate_task_descriptors(expected_split=...)`) MUST redact invalid splits!
    """
    import datetime as _dt
    from decimal import Decimal as _Decimal
    import scripts.h100_driver as _h100_drv
    from gateaudit.appworld_pool import TaskDescriptor, _validate_task_descriptors, verify_split_counts
    from gateaudit.runner import (
        CohortExecutionBackend,
        Phase2ReleaseAuthorization,
        run_same_matrix_residency_intervention,
    )

    auth_a = "a" * 64
    rates_ok = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    t_pre = _dt.datetime(2026, 11, 25, 2, 55, 0, tzinfo=_dt.timezone.utc)
    t_post_closed = _dt.datetime(2026, 11, 25, 4, 10, 0, tzinfo=_dt.timezone.utc)

    sum_pre = {
        "metered_cost": "10.00000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-10.00000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "10.00000000", "deployed_apps": "0E-8"},
    }
    b_pre = parse_and_validate_modal_billing(sum_pre, rates_ok, platform_timeout_s=6840, now_utc=t_pre)

    # 1a. P0-1a: Failed summary query + valid same-app report rows ($12 H100 + $1 CPU + $1 Memory = $14)
    #     MUST retain $14 exposure and flag budget_ceiling_exceeded=True!
    res_sum_fail: Dict[str, Any] = {"ok": True}
    obs_sum_fail = apply_post_run_billing_compliance(
        res_sum_fail, billing_pre=b_pre, billing_post=None, billing_error="summary RPC timeout",
        observed_cost="4.0", auth_projected_max_usd="8.9536",
        app_id="ap-big14", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=[
            {"object_id": "ap-big14", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "12.00000000"},
            {"object_id": "ap-big14", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "1.00000000"},
            {"object_id": "ap-big14", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "1.00000000"},
        ],
    )
    assert obs_sum_fail == _Decimal("14.00000000")
    assert res_sum_fail["budget_ceiling_exceeded"] is True
    assert res_sum_fail["billing_compliance_passed"] is False
    assert res_sum_fail["billing_compliance_status"] == "hold_cumulative_budget_ceiling_exceeded"
    assert _Decimal(res_sum_fail["billing_attributed_app_cost_exact"]) == _Decimal("14")

    # 1b. P0-1b (reverse direction): Report failure + valid summary workspace delta ($12.01) MUST retain $12.01!
    sum_post_1201 = {
        "metered_cost": "22.01000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-22.01000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "22.01000000", "deployed_apps": "0E-8"},
    }
    b_post_1201 = parse_and_validate_modal_billing(
        sum_post_1201, rates_ok, platform_timeout_s=6840, now_utc=t_post_closed, enforce_free_credit_policy=False
    )
    res_rep_fail: Dict[str, Any] = {"ok": True}
    obs_rep_fail = apply_post_run_billing_compliance(
        res_rep_fail, billing_pre=b_pre, billing_post=b_post_1201, billing_error=None,
        observed_cost="4.0", auth_projected_max_usd="8.9536",
        app_id="ap-repfail", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=None, billing_report_error="report endpoint 503",
    )
    assert obs_rep_fail == _Decimal("12.01000000")
    assert res_rep_fail["budget_ceiling_exceeded"] is True
    assert res_rep_fail["billing_compliance_status"] == "hold_cumulative_budget_ceiling_exceeded"

    # 1c. P0-1c: Malformed optional `ephemeral_apps` MUST NOT discard already-valid workspace delta ($11.00)!
    b_post_bad_eph = json.loads(json.dumps(b_post_1201))
    b_post_bad_eph["metered_cost_exact"] = "21.00000000"
    b_post_bad_eph["credits_used_exact"] = "21.00000000"
    b_post_bad_eph["compute_metered_exact"] = "21.00000000"
    b_post_bad_eph["raw_summary"]["metered_cost_breakdown"]["ephemeral_apps"] = "not-a-number"
    res_bad_eph: Dict[str, Any] = {"ok": True}
    obs_bad_eph = apply_post_run_billing_compliance(
        res_bad_eph, billing_pre=b_pre, billing_post=b_post_bad_eph, billing_error=None,
        observed_cost="4.0", auth_projected_max_usd="8.9536",
        app_id="ap-badeph", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=[
            {"object_id": "ap-badeph", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "4.00"},
            {"object_id": "ap-badeph", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.50"},
            {"object_id": "ap-badeph", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.50"},
        ],
    )
    assert obs_bad_eph == _Decimal("11.00000000")
    assert res_bad_eph["billing_compliance_passed"] is False
    assert res_bad_eph["billing_compliance_status"] == "hold_unverifiable_post_run_billing"

    # 2. P0-2: Unrelated next-hour charge ($4.97 in 04:00Z) OR Network Egress ($4.97 in 03:00Z) MUST HOLD
    #    against container_min_cost_usd=$3.927 while retaining total $5.00 in total_app_cost!
    sum_post_500 = {
        "metered_cost": "15.00000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-15.00000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.00000000", "deployed_apps": "0E-8"},
    }
    b_post_500 = parse_and_validate_modal_billing(
        sum_post_500, rates_ok, platform_timeout_s=6840, now_utc=t_post_closed, enforce_free_credit_policy=False
    )
    for label_p2, extra_row in (
        ("next_hour", {"object_id": "ap-p02", "interval_start": "2026-11-25T04:00:00", "resource": "H100", "cost": "4.97"}),
        ("egress", {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "Network Egress", "cost": "4.97"}),
    ):
        res_p2: Dict[str, Any] = {"ok": True}
        obs_p2 = apply_post_run_billing_compliance(
            res_p2, billing_pre=b_pre, billing_post=b_post_500, billing_error=None,
            observed_cost="3.927", container_min_cost_usd="3.927", auth_projected_max_usd="8.9536",
            app_id="ap-p02", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:50:00Z",
            billing_report_rows=[
                {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.01"},
                {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.01"},
                {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.01"},
                extra_row,
            ],
        )
        assert res_p2["billing_compliance_passed"] is False, label_p2
        assert res_p2["billing_compliance_status"] == "hold_unposted_or_unattributable_post_run_billing", label_p2
        assert _Decimal(res_p2["billing_attributed_app_cost_exact"]) == _Decimal("5.00"), label_p2
        assert _Decimal(res_p2["billing_attributed_qualifying_compute_cost_exact"]) == _Decimal("0.03"), label_p2
        assert obs_p2 == _Decimal("8.9536"), label_p2

    # 3a. P0-3a: billed_cost="0.01" + later malformed report timestamp MUST preserve `hold_credit_only_policy_violation`!
    sum_post_paid = {
        "metered_cost": "15.01000000", "billed_cost": "0.01000000",
        "adjustments": {"credits": "-15.00000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.01000000", "deployed_apps": "0E-8"},
    }
    b_post_paid = parse_and_validate_modal_billing(
        sum_post_paid, rates_ok, platform_timeout_s=6840, now_utc=t_post_closed, enforce_free_credit_policy=False
    )
    res_paid_mal: Dict[str, Any] = {"ok": True}
    apply_post_run_billing_compliance(
        res_paid_mal, billing_pre=b_pre, billing_post=b_post_paid, billing_error=None,
        observed_cost="4.0", auth_projected_max_usd="8.9536",
        app_id="ap-paid", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=[
            {"object_id": "ap-paid", "interval_start": "BAD-TIMESTAMP", "resource": "H100", "cost": "4.00"},
        ],
    )
    assert res_paid_mal["billing_compliance_passed"] is False
    assert res_paid_mal["billing_compliance_status"] == "hold_credit_only_policy_violation"
    assert _Decimal(res_paid_mal["billing_post_run_nonzero_billed_alert"]) == _Decimal("0.01")

    # 3b & 4 (P0-3b + P1 #1): Recovering `unverified_stop` with prior `hold_credit_only_policy_violation`
    # MUST REFUSE clearing to verified billing; AND identical exact replay `"8.95361"` (stored upward as
    # `8.9537`) MUST succeed idempotently while lower `"8.95360"` fails!
    import time as _time
    g_r15 = tmp_path / "r15_auth"
    g_r15.mkdir()
    l_r15 = g_r15 / "ledger.json"
    bootstrap_spend_ledger(ledger_path=l_r15, guard_root=g_r15)
    reserve_path_d_spend_slot(
        ledger_path=l_r15, guard_root=g_r15, attempt_id="att_unv_hard",
        mode="path_d_pilot", platform_timeout_s=6840, projected_max_usd=8.9536,
        remaining_free_credit_usd=14.0, authority_code_sha256=auth_a,
    )
    tk_r15 = build_volume_admission_ticket(
        attempt_id="att_unv_hard", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tkr15_" + "r" * 24,
        authority_code_sha256=auth_a,
    )
    (g_r15 / "tickets").mkdir(parents=True, exist_ok=True)
    (g_r15 / "tickets" / "att_unv_hard.json").write_text(json.dumps(tk_r15), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_r15, attempt_id="att_unv_hard", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=tk_r15["ticket_token"],
        ledger_path=l_r15, expected_authority_code_sha256=auth_a,
    )
    rec_unv = reconcile_with_owner_terminal_evidence(
        ledger_path=l_r15, guard_root=g_r15, attempt_id="att_unv_hard",
        requested_status="unverified_stop", observed_cost_usd="8.95361",
        billing_status="hold_credit_only_policy_violation",
        expected_authority_code_sha256=auth_a,
    )
    assert rec_unv["status"] == "unverified_stop"
    assert rec_unv["billing_status"] == "hold_credit_only_policy_violation"
    write_volume_terminal_marker(g_r15, "att_unv_hard", {
        "attempt_id": "att_unv_hard",
        "mode": "path_d_pilot",
        "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z",
        "terminal_utc": "2026-11-25T03:50:00Z",
        "ok": True,
        "driver_rc": 0,
        "driver_timed_out": False,
        "final_summary_present": True,
        "pre_commit_container_ns": 3_000_000_000_000,
        "pre_commit_container_s": 3000.0,
        "fatal_error": None,
        "modal_app_id": "ap-att_unv_hard",
        "driver_pg_verified_dead": True,
        "sglang_pg_verified_dead": True,
        "teardown_error": None,
    })
    # Attempting to clear hard policy hold during recovery from unverified_stop -> completed_ok MUST RAISE!
    with pytest.raises(RuntimeError, match="hard credit-only policy hold|without authority-verified"):
        reconcile_with_owner_terminal_evidence(
            ledger_path=l_r15, guard_root=g_r15, attempt_id="att_unv_hard",
            requested_status="completed_ok", observed_cost_usd="8.95361",
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=_make_verified_billing_evidence(l_r15, "att_unv_hard", cost_str="8.95361", guard_root=g_r15),
            expected_authority_code_sha256=auth_a,
        )
    # Settling while keeping the hard policy hold succeeds, storing exact `"8.95361"` and rounded `8.9537`!
    rec_fin = reconcile_with_owner_terminal_evidence(
        ledger_path=l_r15, guard_root=g_r15, attempt_id="att_unv_hard",
        requested_status="completed_ok", observed_cost_usd="8.95361",
        billing_status="hold_credit_only_policy_violation",
        expected_authority_code_sha256=auth_a,
    )
    assert rec_fin["status"] == "completed_ok"
    assert rec_fin["reconciled_cost_usd"] == 8.9537
    assert rec_fin["reconciled_cost_usd_exact"] == "8.95361"
    # P1 #1: Identical exact replay `"8.95361"` MUST succeed idempotently!
    rec_replay_ok = reconcile_with_owner_terminal_evidence(
        ledger_path=l_r15, guard_root=g_r15, attempt_id="att_unv_hard",
        requested_status="completed_ok", observed_cost_usd="8.95361",
        billing_status="hold_credit_only_policy_violation",
        expected_authority_code_sha256=auth_a,
    )
    assert rec_replay_ok["reconciled_cost_usd_exact"] == "8.95361"
    # Lower replay `"8.95360"` MUST still be refused!
    with pytest.raises(RuntimeError, match="RECONCILE REFUSED"):
        reconcile_with_owner_terminal_evidence(
            ledger_path=l_r15, guard_root=g_r15, attempt_id="att_unv_hard",
            requested_status="completed_ok", observed_cost_usd="8.95360",
            billing_status="hold_credit_only_policy_violation",
            expected_authority_code_sha256=auth_a,
        )

    # 5. P0-4: Escaping backend `OSError("injected backend disk I/O failure")` during step execution
    #    MUST invalidate the cell (`status="worker_error"`, `tgc_pass=None`, `digest=""`), quarantine/respawn
    #    the worker slot, AND propagate past Stage D with ZERO accepted checkpoint record — while
    #    ordinary agent-code errors (`1 / 0` in local_sqlite) remain cleanly distinguished!
    import queue as _queue
    import types as _types
    import gateaudit.appworld_pool as _awp

    # 5a. Exact reproduction of real `backend="appworld"` worker + controller path with escaping OSError
    #     followed by an `evaluate()` that would return failing verdict `success=False`:
    eval_calls_aw = {"n": 0}
    fake_aw_mod = _types.ModuleType("appworld")

    class _FakeAppWorldIO:
        def __init__(self, task_id: str, experiment_name: str, timeout_seconds: Any = None) -> None:
            self.task_id = task_id
            self.experiment_name = experiment_name

        def execute(self, code: str) -> str:
            raise OSError("injected backend disk I/O failure")

        def evaluate(self, suppress_errors: bool = True) -> Any:
            eval_calls_aw["n"] += 1
            return _types.SimpleNamespace(success=False)

        def close(self) -> None:
            return None

    fake_aw_mod.AppWorld = _FakeAppWorldIO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "appworld", fake_aw_mod)
    aw_root15 = tmp_path / "r15_fake_aw"
    (aw_root15 / "data").mkdir(parents=True, exist_ok=True)
    req_aw15: Any = _queue.Queue()
    resp_aw15: Any = _queue.Queue()
    t_aw15 = threading.Thread(
        target=_awp._worker_main,
        args=(req_aw15, resp_aw15, "appworld", str(tmp_path / "r15_aw_fix"), str(tmp_path / "r15_aw_wrk"), str(aw_root15), 1),
        daemon=True,
    )
    t_aw15.start()
    try:
        assert resp_aw15.get(timeout=10.0)["type"] == "boot_warmup"
        assert resp_aw15.get(timeout=10.0)["type"] == "ready"
        req_aw15.put({"cmd": "open_session", "req_id": 1, "task_id": "dev_fam_000_1", "experiment_name": "exp_aw_io"})
        assert resp_aw15.get(timeout=10.0)["type"] == "session_opened"
        req_aw15.put({
            "cmd": "step_session", "req_id": 2, "task_id": "dev_fam_000_1", "experiment_name": "exp_aw_io",
            "code": "print('hi')",
        })
        m_aw_step = resp_aw15.get(timeout=10.0)
        assert m_aw_step["type"] == "step_result"
        assert m_aw_step["backend_error"] is True
        assert m_aw_step["worker_dirty"] is True
        assert "injected backend disk I/O failure" in str(m_aw_step["error"])
        assert eval_calls_aw["n"] == 0
    finally:
        req_aw15.put({"cmd": "shutdown"})
        t_aw15.join(timeout=5.0)
        monkeypatch.delitem(sys.modules, "appworld", raising=False)

    # 5b. `local_sqlite` distinguishes escaping backend OSError (`backend_error=True`) from ordinary
    #     agent-code ZeroDivisionError (`backend_error=False`)!
    orig_exec = _awp.LocalSQLiteWorld.execute

    def _inject_oserror_exec(self_w: Any, code: str, *, wrap_agent_errors: bool = False) -> Tuple[str, float]:
        if "TRIGGER_OSERROR" in code:
            raise OSError("injected backend disk I/O failure")
        return orig_exec(self_w, code, wrap_agent_errors=wrap_agent_errors)

    monkeypatch.setattr(_awp.LocalSQLiteWorld, "execute", _inject_oserror_exec)
    req_q15: Any = _queue.Queue()
    resp_q15: Any = _queue.Queue()
    fix_dir15 = tmp_path / "r15_io_fix"
    wrk_dir15 = tmp_path / "r15_io_wrk"
    fix_dir15.mkdir(parents=True, exist_ok=True)
    wrk_dir15.mkdir(parents=True, exist_ok=True)
    t_wrk15 = threading.Thread(
        target=_awp._worker_main,
        args=(req_q15, resp_q15, "local_sqlite", str(fix_dir15), str(wrk_dir15), None, 1),
        daemon=True,
    )
    t_wrk15.start()
    try:
        assert resp_q15.get(timeout=10.0)["type"] == "boot_warmup"
        assert resp_q15.get(timeout=10.0)["type"] == "ready"
        req_q15.put({"cmd": "open_session", "req_id": 1, "task_id": "dev_fam_000_1", "experiment_name": "exp_io"})
        assert resp_q15.get(timeout=10.0)["type"] == "session_opened"
        # Ordinary agent error: recoverable (`backend_error=False`)
        req_q15.put({
            "cmd": "step_session", "req_id": 2, "task_id": "dev_fam_000_1", "experiment_name": "exp_io",
            "code": "1 / 0",
        })
        m_agent_err = resp_q15.get(timeout=10.0)
        assert m_agent_err["backend_error"] is False and m_agent_err["worker_dirty"] is False
        assert "ZeroDivisionError" in str(m_agent_err["error"])
        # Escaping backend OSError: fatal (`backend_error=True, worker_dirty=True`)
        req_q15.put({
            "cmd": "step_session", "req_id": 3, "task_id": "dev_fam_000_1", "experiment_name": "exp_io",
            "code": "TRIGGER_OSERROR",
        })
        m_step15 = resp_q15.get(timeout=10.0)
        assert m_step15["type"] == "step_result"
        assert m_step15["backend_error"] is True
        assert m_step15["worker_dirty"] is True
        assert "injected backend disk I/O failure" in str(m_step15["error"])
    finally:
        req_q15.put({"cmd": "shutdown"})
        t_wrk15.join(timeout=5.0)
        monkeypatch.setattr(_awp.LocalSQLiteWorld, "execute", orig_exec)

    # 5c. Real controller + spawned pool + Stage D end-to-end: backend_error=True step result
    #     MUST abort BEFORE grading (`status="worker_error"`, `tgc_pass=None`, `digest=""`),
    #     respawn the worker PID, AND propagate past Stage D with ZERO accepted checkpoint record!
    orig_recv = IsolatedAppWorldPool._recv_before_deadline

    def _inject_backend_io_reply(self_p: Any, slot: Any, deadline: float) -> Tuple[str, Any]:
        st_r, msg_r = orig_recv(self_p, slot, deadline)
        if (
            st_r == "ok"
            and isinstance(msg_r, dict)
            and msg_r.get("type") == "step_result"
            and "INJECT_IO" in str(msg_r.get("output", ""))
        ):
            msg_r = dict(msg_r)
            msg_r["output"] = ""
            msg_r["backend_error"] = True
            msg_r["worker_dirty"] = True
            msg_r["error"] = "OSError: injected backend disk I/O failure"
        return st_r, msg_r

    monkeypatch.setattr(IsolatedAppWorldPool, "_recv_before_deadline", _inject_backend_io_reply)
    try:
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as pool_io:
            pid_before = pool_io.worker_pids[0]
            res_io = pool_io.run_interactive_session(
                0, "dev_fam_000_1", "exp_io_fault",
                lambda step_idx, _out: "print('INJECT_IO')" if step_idx == 1 else None,
                max_steps=4,
            )
            assert res_io.status == "worker_error"
            assert res_io.tgc_pass is None
            assert res_io.digest == ""
            assert res_io.error is not None and "injected backend disk I/O failure" in res_io.error
            assert pool_io.worker_pids[0] != pid_before  # Slot quarantined & respawned!

        call_ctr = {"n": 0}

        def _mock_llm_io(in_ids: Tuple[int, ...], _sp: Dict[str, Any]) -> Tuple[str, int]:
            rendered = bytes(in_ids).decode("utf-8", errors="ignore")
            if "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1" in rendered:
                return "READY", 0
            if "Produce a concise factual working-memory summary" in rendered:
                return "SUMMARY: ok.", 0
            if rendered.count("<tool_response>") == 0:
                if "SCHEMA" in rendered:
                    call_ctr["n"] += 1
                    return "<think>io</think>\n```python\nprint('INJECT_IO')\n```", 0
                return "<think>explore</think>\n```python\nprint('EXPLORE')\n```", 0
            return "<think>done</think>\nTASK_COMPLETE", 0

        out_io = tmp_path / "path_d_io_fault"
        with _LocalMockSGLangServer(_mock_llm_io) as srv_io:
            with pytest.raises(RuntimeError, match="Stage D .* non-OK cell.*worker_error"):
                _run_path_d_pilot(
                    model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_io.base_url,
                    out_dir=out_io, num_workers=2, step_timeout_s=30.0, task_timeout_s=60.0,
                    regime="A_same_oracle_deterministic", image_tag="test-local",
                    deadline_epoch=_time.time() + 4000.0, anchor_phase1b_dir=None,
                    amendment_id="S2-R1-PATH-D", pool_backend="local_sqlite", use_mock_tokenizer=True,
                )
        assert call_ctr["n"] >= 1
        assert not (out_io / "stage_d_scaffold_screen.json").exists()
        assert not (out_io / "path_d_summary.json").exists()
        for ck in out_io.glob("stage_d_*.jsonl"):
            for ln in ck.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec_ck = json.loads(ln)
                    assert rec_ck.get("candidate") != 1
    finally:
        monkeypatch.setattr(IsolatedAppWorldPool, "_recv_before_deadline", orig_recv)

    # 6. P1 #2: Scored/measured backend omitting `harness_roster_sha256` MUST fail closed in BOTH
    #    `run_sealed_cohort_policy` AND `run_same_matrix_residency_intervention`, AND public split
    #    validators MUST redact invalid `expected_split` and `split`!
    dev_t = make_synthetic_appworld_split("dev")[:3]
    with pytest.raises(ValueError) as exc_vs:
        verify_split_counts("secret_bad_split_777", dev_t)
    assert "secret_bad_split_777" not in str(exc_vs.value) and "redacted" in str(exc_vs.value)
    with pytest.raises(ValueError) as exc_es:
        _validate_task_descriptors(dev_t, expected_split="secret_expected_888", require_complete_families=False)
    assert "secret_expected_888" not in str(exc_es.value) and "redacted" in str(exc_es.value)

    class _NoRosterMeasuredBackend(CohortExecutionBackend):
        supported_regimes = frozenset({"A_same_oracle_deterministic"})
        timing_provenance = "measured_wall"
        backend_revision = "custom_scored_v1"

    be_no_roster = _NoRosterMeasuredBackend()
    roster_ok = compute_harness_roster_sha256(make_default_full_harnesses())
    with pytest.raises(ValueError, match="harness_roster_sha256"):
        run_sealed_cohort_policy(
            cohort_id="cohort_noroster",
            tasks=dev_t,
            M=4,
            tie_ranks=(0, 1, 2, 3),
            regime="A_same_oracle_deterministic",
            policy_arm="fixed_full_no_proxy",
            backend=be_no_roster,
            harness_roster_sha256=roster_ok,
            blind_release_mode=False,
        )
    with pytest.raises(ValueError, match="harness_roster_sha256"):
        run_same_matrix_residency_intervention(
            cohort_id="cohort_noroster_iv",
            tasks=dev_t,
            M=4,
            tie_ranks=(0, 1, 2, 3),
            policy_arm="fixed_full_no_proxy",
            backend=be_no_roster,
            harness_roster_sha256=roster_ok,
            warm_residency=0.9,
            cold_residency=0.0,
            blind_release_mode=False,
        )
    prot_t = make_synthetic_appworld_split("test_normal")[:3]
    prot_auth = Phase2ReleaseAuthorization.create_verified(
        dev_screen_manifest_sha256="b" * 64,
        harness_roster_sha256=roster_ok,
        selector_model_sha256="c" * 64,
    )
    with pytest.raises(ProtectedSplitComplianceError, match="harness_roster_sha256"):
        run_sealed_cohort_policy(
            cohort_id="cohort_prot_noroster",
            tasks=prot_t,
            M=4,
            tie_ranks=(0, 1, 2, 3),
            regime="A_same_oracle_deterministic",
            policy_arm="fixed_full_no_proxy",
            backend=be_no_roster,
            harness_roster_sha256=roster_ok,
            release_authorization=prot_auth,
            blind_release_mode=True,
        )
    with pytest.raises(ProtectedSplitComplianceError, match="harness_roster_sha256"):
        run_same_matrix_residency_intervention(
            cohort_id="cohort_prot_noroster_iv",
            tasks=prot_t,
            M=4,
            tie_ranks=(0, 1, 2, 3),
            policy_arm="fixed_full_no_proxy",
            backend=be_no_roster,
            harness_roster_sha256=roster_ok,
            warm_residency=0.9,
            cold_residency=0.0,
            release_authorization=prot_auth,
            blind_release_mode=True,
        )


def test_s2_r16_regressions_query_boundary_claim_recheck_grant_limit_zombie_slot_and_strict_stage_d(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exhaustive regressions for S2-R16 P0-1..P0-3 and P1 #1..#4:
      1. P0-1 (actual post-run query boundary): missing/failing `modal billing rates --json` OR malformed
         `ephemeral_apps` inside the raw summary JSON MUST NOT discard the returned summary's `$12.01`
         exposure or hard `$0.01` nonzero-billed credit-policy HOLD!
      2. P0-2 (intervening late-evidence HOLD or cost hike between `reserve` and `claim`): BOTH
         `verify_attempt_admissible_for_claim` (pre-dispatch gate) AND `claim_volume_admission_ticket`
         (in-container claim lock) MUST REFUSE a pending Path D reservation when an earlier preflight
         is raised to `$3.00` (`$11.9536 > $11.50`) OR placed on a hard credit-policy HOLD without raising cost!
      3. P0-3 (frozen pre-run `$30.00` configured Starter grant before clamping): post-run credits/compute
         of `$30.01` with zero billed/plan cost MUST NOT clear as `verified_zero_billed_attributed_credit_only`!
      4. P1 #1 (worker death confirmation): a worker stub still alive after SIGTERM+SIGKILL MUST retain its
         handle, keep `slot.quarantined=True`, and refuse replacement!
      5. P1 #2 (Stage D strict outcome validation): `tgc_pass=True`, `tgc_pass=1.0`, `status="ok"` with
         `timed_out=True` or non-null `error` MUST all fail closed BEFORE appending to any Stage D checkpoint!
      6. P1 #3 (direct `begin_cohort_run` & split-first redaction): unknown split & mutated dev roster fail
         closed on `SGLangAppWorldBackend.begin_cohort_run`, and `verify_split_counts("test_normal", ...)`
         NEVER echoes unsafe IDs from a mislabeled `dev` descriptor!
      7. P1 #4 (attested allocation window): `02:59` client submission with `03:10-03:30` attested container
         allocation passes closed-hour verification using `03:00Z` rows without demanding nonexistent `02:00Z` rows!
    """
    import datetime as _dt
    from decimal import Decimal as _Decimal
    import subprocess as _subp
    import time as _time
    import scripts.h100_driver as _h100_drv
    import gateaudit.spend_guard as _sg
    from gateaudit.appworld_pool import TaskDescriptor, verify_split_counts
    from gateaudit.spend_guard import (
        query_post_run_modal_billing_summary_and_rates,
        verify_attempt_admissible_for_claim,
    )

    auth_a = "c" * 64
    rates_ok = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    t_pre = _dt.datetime(2026, 11, 25, 2, 55, 0, tzinfo=_dt.timezone.utc)
    sum_pre = {
        "metered_cost": "10.00000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-10.00000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "10.00000000", "deployed_apps": "0E-8"},
    }
    b_pre = parse_and_validate_modal_billing(sum_pre, rates_ok, platform_timeout_s=6840, now_utc=t_pre)

    # 1. P0-1: Test AT THE ACTUAL `_query_post_run_modal_billing_summary_and_rates` CLI boundary!
    raw_sum_paid_2201 = {
        "metered_cost": "22.01000000", "billed_cost": "0.01000000",
        "adjustments": {"credits": "-22.00000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "22.01000000", "deployed_apps": "0E-8"},
    }
    raw_sum_bad_eph = json.loads(json.dumps(raw_sum_paid_2201))
    raw_sum_bad_eph["metered_cost_breakdown"]["ephemeral_apps"] = "malformed_eph"

    for case_name, sum_payload, fail_rates in (
        ("missing_rates", raw_sum_paid_2201, True),
        ("malformed_ephemeral", raw_sum_bad_eph, False),
    ):
        def _fake_check_output(cmd: List[str], **_kw: Any) -> str:
            if "summary" in cmd:
                return json.dumps(sum_payload)
            if "rates" in cmd:
                if fail_rates:
                    raise _subp.CalledProcessError(1, cmd, "rates unavailable")
                return json.dumps(rates_ok)
            raise AssertionError(f"unexpected cmd {cmd}")

        monkeypatch.setattr(_sg.subprocess, "check_output", _fake_check_output)
        monkeypatch.setattr(_sg, "_utc_now_iso", lambda: "2026-11-25T04:10:00Z")
        post_obj, post_err = query_post_run_modal_billing_summary_and_rates()
        assert post_obj is not None and post_err is not None, case_name
        res_q1: Dict[str, Any] = {"ok": True}
        obs_q1 = apply_post_run_billing_compliance(
            res_q1,
            billing_pre=b_pre,
            billing_post=post_obj,
            billing_error=post_err,
            observed_cost="4.0",
            auth_projected_max_usd="8.9536",
            app_id="ap-q1",
            run_started_utc="2026-11-25T03:00:00Z",
            run_finished_utc="2026-11-25T03:50:00Z",
            billing_report_rows=[
                {"object_id": "ap-q1", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "4.00"},
                {"object_id": "ap-q1", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.50"},
                {"object_id": "ap-q1", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.50"},
            ],
        )
        assert obs_q1 == _Decimal("12.01000000"), case_name
        assert res_q1["budget_ceiling_exceeded"] is True, case_name
        assert res_q1["billing_compliance_passed"] is False, case_name
        assert res_q1["billing_compliance_status"] == "hold_credit_only_policy_violation", case_name
        assert _Decimal(res_q1["billing_post_run_nonzero_billed_alert"]) == _Decimal("0.01"), case_name
    monkeypatch.undo()

    # 2. P0-2: Intervening late-evidence cost hike ($0.7854 -> $3.00) OR hard policy HOLD on finalized
    #    preflight A MUST block claiming already-reserved Path D B at BOTH pre-dispatch AND claim lock!
    for subcase in ("late_cost_hike_budget_hold", "late_hard_policy_hold_same_cost"):
        g_p2 = tmp_path / f"r16_p02_{subcase}"
        g_p2.mkdir()
        l_p2 = g_p2 / "ledger.json"
        bootstrap_spend_ledger(ledger_path=l_p2, guard_root=g_p2)
        t_p2_0 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
        t_p2_settle = _dt.datetime(2026, 11, 25, 4, 1, 0, tzinfo=_dt.timezone.utc)
        t_p2_next = _dt.datetime(2026, 11, 25, 4, 5, 0, tzinfo=_dt.timezone.utc)
        # Finalize preflight A cleanly at $0.7854 with verified billing
        reserve_path_d_spend_slot(
            ledger_path=l_p2, guard_root=g_p2, attempt_id="att_pf_a", mode="preflight",
            platform_timeout_s=600, projected_max_usd=0.7854, remaining_free_credit_usd=14.0,
            authority_code_sha256=auth_a, now_utc=t_p2_0,
        )
        tk_a = build_volume_admission_ticket(
            attempt_id="att_pf_a", mode="preflight", max_allocation_minutes=10,
            platform_timeout_s=600, projected_max_usd=0.7854, ticket_token="tka_" + "a" * 24,
            authority_code_sha256=auth_a, now_utc=t_p2_0,
        )
        (g_p2 / "tickets").mkdir(parents=True, exist_ok=True)
        (g_p2 / "tickets" / "att_pf_a.json").write_text(json.dumps(tk_a), encoding="utf-8")
        claim_volume_admission_ticket(
            guard_root=g_p2, attempt_id="att_pf_a", expected_mode="preflight",
            expected_max_allocation_minutes=10, expected_ticket_token=tk_a["ticket_token"],
            ledger_path=l_p2, expected_authority_code_sha256=auth_a, now_epoch=t_p2_0.timestamp(),
        )
        write_volume_terminal_marker(g_p2, "att_pf_a", {
            "attempt_id": "att_pf_a", "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 500_000_000_000, "pre_commit_container_s": 500.0, "fatal_error": None,
            "modal_app_id": "ap-att_pf_a",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        reconcile_with_owner_terminal_evidence(
            guard_root=g_p2, ledger_path=l_p2, attempt_id="att_pf_a",
            requested_status="completed_ok", observed_cost_usd="0.7854",
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=_make_verified_billing_evidence(l_p2, "att_pf_a", cost_str="0.7854", guard_root=g_p2),
            expected_authority_code_sha256=auth_a, now_utc=t_p2_settle,
        )
        # Reserve Path D B at $8.9536 ($0.7854 + $8.9536 = $9.7390 <= $11.50)
        reserve_path_d_spend_slot(
            ledger_path=l_p2, guard_root=g_p2, attempt_id="att_pd_b", mode="path_d_pilot",
            platform_timeout_s=6840, projected_max_usd=8.9536, remaining_free_credit_usd=13.0,
            authority_code_sha256=auth_a, now_utc=t_p2_next,
        )
        tk_b = build_volume_admission_ticket(
            attempt_id="att_pd_b", mode="path_d_pilot", max_allocation_minutes=114,
            platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tkb_" + "b" * 24,
            authority_code_sha256=auth_a, now_utc=t_p2_next,
        )
        (g_p2 / "tickets" / "att_pd_b.json").write_text(json.dumps(tk_b), encoding="utf-8")
        # Intervening late evidence arrives on A BEFORE B claims!
        if subcase == "late_cost_hike_budget_hold":
            ev_p2_late = _make_verified_billing_evidence(l_p2, "att_pf_a", cost_str="3.00", guard_root=g_p2)
            ev_p2_late["billing_post"]["queried_started_utc"] = "2026-11-25T04:04:00Z"
            ev_p2_late["billing_post"]["queried_utc"] = "2026-11-25T04:04:05Z"
            reconcile_with_owner_terminal_evidence(
                guard_root=g_p2, ledger_path=l_p2, attempt_id="att_pf_a",
                requested_status="completed_ok", observed_cost_usd="3.00",
                billing_status="verified_zero_billed_attributed_credit_only",
                billing_evidence=ev_p2_late,
                expected_authority_code_sha256=auth_a, now_utc=t_p2_next,
            )
        else:
            reconcile_with_owner_terminal_evidence(
                guard_root=g_p2, ledger_path=l_p2, attempt_id="att_pf_a",
                requested_status="completed_ok", observed_cost_usd="0.7854",
                billing_status="hold_credit_only_policy_violation",
                expected_authority_code_sha256=auth_a, now_utc=t_p2_next,
            )
        # BOTH pre-dispatch admissibility check AND claim lock MUST REFUSE B!
        with pytest.raises(RuntimeError, match="BILLING GUARD REFUSED"):
            verify_attempt_admissible_for_claim(
                guard_root=g_p2, ledger_path=l_p2, attempt_id="att_pd_b",
                expected_mode="path_d_pilot", expected_max_allocation_minutes=114,
                expected_ticket_token=tk_b["ticket_token"], expected_authority_code_sha256=auth_a,
                now_epoch=t_p2_next.timestamp(),
            )
        with pytest.raises(RuntimeError, match="BILLING GUARD REFUSED"):
            claim_volume_admission_ticket(
                guard_root=g_p2, ledger_path=l_p2, attempt_id="att_pd_b",
                expected_mode="path_d_pilot", expected_max_allocation_minutes=114,
                expected_ticket_token=tk_b["ticket_token"], expected_authority_code_sha256=auth_a,
                now_epoch=t_p2_next.timestamp(),
            )
        assert not (g_p2 / "claimed" / "att_pd_b.claim.json").exists()
        led_after = json.loads(l_p2.read_text(encoding="utf-8"))
        assert led_after["attempts"]["att_pd_b"]["status"] == "reserved"

    # 3. P0-3: Configured `$30.00` Starter grant exceeded (`$21.04 -> $30.01`, zero billed/plan cost,
    #    complete closed-hour rows) MUST NOT clear as `verified_zero_billed_attributed_credit_only`!
    sum_pre_2104 = {
        "metered_cost": "21.04000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-21.04000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "21.04000000", "deployed_apps": "0E-8"},
    }
    b_pre_2104 = parse_and_validate_modal_billing(sum_pre_2104, rates_ok, platform_timeout_s=6840, now_utc=t_pre)
    assert _Decimal(b_pre_2104["remaining_free_credit_exact"]) == _Decimal("8.96000000")
    sum_post_3001 = {
        "metered_cost": "30.01000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-30.01000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "30.01000000", "deployed_apps": "0E-8"},
    }
    t_post_closed = _dt.datetime(2026, 11, 25, 4, 10, 0, tzinfo=_dt.timezone.utc)
    b_post_3001 = parse_and_validate_modal_billing(
        sum_post_3001, rates_ok, platform_timeout_s=6840, now_utc=t_post_closed, enforce_free_credit_policy=False
    )
    assert b_post_3001["configured_credit_grant_exceeded"] is True
    assert _Decimal(b_post_3001["unclamped_remaining_free_credit_exact"]) == _Decimal("-0.01000000")
    res_g30: Dict[str, Any] = {"ok": True}
    obs_g30 = apply_post_run_billing_compliance(
        res_g30,
        billing_pre=b_pre_2104,
        billing_post=b_post_3001,
        billing_error=None,
        observed_cost="8.9536",
        container_min_cost_usd="8.9536",
        auth_projected_max_usd="8.9536",
        app_id="ap-g30",
        run_started_utc="2026-11-25T03:00:00Z",
        run_finished_utc="2026-11-25T03:55:00Z",
        billing_report_rows=[
            {"object_id": "ap-g30", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "7.50"},
            {"object_id": "ap-g30", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.73"},
            {"object_id": "ap-g30", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.74"},
        ],
    )
    assert obs_g30 == _Decimal("8.97000000")
    assert res_g30["billing_compliance_passed"] is False
    assert res_g30["billing_compliance_status"] == "hold_credit_only_policy_violation"
    assert res_g30["billing_post_run_configured_grant_exceeded"] is True
    assert _Decimal(res_g30["billing_post_run_configured_grant_overage_exact"]) == _Decimal("0.01000000")

    # 4. P1 #1: Zombie worker stub still alive after SIGTERM + SIGKILL MUST retain handle, quarantine slot,
    #    and REFUSE replacement spawn!
    class _ImmortalProcStub:
        def __init__(self) -> None:
            self.term_calls = 0
            self.kill_calls = 0
        def is_alive(self) -> bool:
            return True
        def terminate(self) -> None:
            self.term_calls += 1
        def kill(self) -> None:
            self.kill_calls += 1
        def join(self, timeout: Optional[float] = None) -> None:
            return None

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as pool_z:
        slot0 = pool_z._slots[0]
        orig_proc = slot0.proc
        stub_z = _ImmortalProcStub()
        slot0.proc = stub_z
        try:
            assert slot0.kill() is False
            assert stub_z.term_calls == 1 and stub_z.kill_calls == 1
            assert slot0.proc is stub_z  # Handle retained, NEVER discarded!
            assert slot0.quarantined is True
            with pytest.raises(RuntimeError, match="did not terminate after SIGKILL"):
                slot0.respawn()
            assert slot0.proc is stub_z and slot0.quarantined is True
            pool_z._safe_respawn_slot(slot0)
            assert slot0.proc is stub_z and slot0.quarantined is True
        finally:
            slot0.proc = orig_proc
            slot0.quarantined = False

    # 5. P1 #2: Stage D `_exec_cells_fresh` MUST reject bool `tgc_pass=True`, float `tgc_pass=1.0`,
    #    `status="ok"` with `timed_out=True`, and `status="ok"` with non-null `error` BEFORE checkpointing!
    orig_rc16 = _h100_drv.run_single_live_cell

    def _fast_p16(in_ids: Tuple[int, ...], _sp: Dict[str, Any]) -> Tuple[str, int]:
        rendered = bytes(in_ids).decode("utf-8", errors="ignore")
        if "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1" in rendered:
            return "READY", 0
        if "Produce a concise factual working-memory summary" in rendered:
            return "SUMMARY: ok.", 0
        if rendered.count("<tool_response>") == 0:
            return "<think>ok</think>\n```python\nprint('OK')\n```", 0
        return "<think>done</think>\nTASK_COMPLETE", 0

    for bad_tag, ev_override in (
        ("bool_tgc", {"tgc_pass": True}),
        ("float_tgc", {"tgc_pass": 1.0}),
        ("timed_out_ok", {"timed_out": True}),
        ("error_ok", {"error": "subtle_err"}),
    ):
        def _inject_bad_ev(*args: Any, _ov: Dict[str, Any] = ev_override, **kwargs: Any) -> Any:
            tr_o = orig_rc16(*args, **kwargs)
            if str(kwargs.get("experiment_prefix", "")).startswith("sd_"):
                return dataclass_replace(tr_o, eval_result=dataclass_replace(tr_o.eval_result, **_ov))
            return tr_o

        out_b16 = tmp_path / f"r16_bad_{bad_tag}"
        with _LocalMockSGLangServer(_fast_p16) as srv_b16:
            monkeypatch.setattr(_h100_drv, "run_single_live_cell", _inject_bad_ev)
            with pytest.raises(RuntimeError, match="Stage D .* non-OK cell"):
                _run_path_d_pilot(
                    model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_b16.base_url,
                    out_dir=out_b16, num_workers=2, step_timeout_s=30.0, task_timeout_s=60.0,
                    regime="A_same_oracle_deterministic", image_tag="test-local",
                    deadline_epoch=_time.time() + 4000.0, anchor_phase1b_dir=None,
                    amendment_id="S2-R1-PATH-D", pool_backend="local_sqlite", use_mock_tokenizer=True,
                )
            monkeypatch.setattr(_h100_drv, "run_single_live_cell", orig_rc16)
        assert not (out_b16 / "stage_d_scaffold_screen.json").exists(), bad_tag
        for ck in out_b16.glob("stage_d_*.jsonl"):
            assert ck.read_text(encoding="utf-8").strip() == "", bad_tag

    # 6. P1 #3: Direct `begin_cohort_run` rejects unknown split & mutated dev roster, AND
    #    `verify_split_counts("test_normal", [dev_descriptor_with_unsafe_id])` NEVER echoes unsafe ID!
    mislabeled_dev = [TaskDescriptor(task_id="secret_leak/bad", family_id="secret_leak/x", split="dev", variant_index=1)]
    with pytest.raises(ValueError) as exc_vsc:
        verify_split_counts("test_normal", mislabeled_dev)
    assert "secret_leak" not in str(exc_vsc.value)

    tok = MockTestTokenizer()
    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv_bcr:
        cli_bcr = SGLangHTTPClient(srv_bcr.base_url, tokenizer=tok)
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as pool_bcr:
            be_bcr = SGLangAppWorldBackend(
                pool=pool_bcr, tokenizer=tok, llm_client=cli_bcr,
                full_harnesses=make_default_full_harnesses(), p1_harnesses=make_default_p1_harnesses(),
            )
            unk_t = (TaskDescriptor(task_id="unk_1", family_id="unk", split="secret_unknown_bcr", variant_index=1),)
            with pytest.raises(ValueError) as exc_unk:
                be_bcr.begin_cohort_run("blk_unk", unk_t)
            assert "secret_unknown_bcr" not in str(exc_unk.value) and "redacted" in str(exc_unk.value)
            be_bcr.harness_roster_sha256 = "0" * 64
            with pytest.raises(ValueError, match="harness_roster_sha256"):
                be_bcr.begin_cohort_run("blk_dev_bad_r", tuple(make_synthetic_appworld_split("dev")[:3]))

    # 7. P1 #4: Client submission at 02:59:50Z with attested container allocation 03:10:00Z-03:30:00Z
    #    passes closed-hour verification using 03:00Z rows without demanding nonexistent 02:00Z rows!
    sum_post_1500 = {
        "metered_cost": "15.00000000", "billed_cost": "0E-8",
        "adjustments": {"credits": "-15.00000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.00000000", "deployed_apps": "0E-8"},
    }
    b_post_1500 = parse_and_validate_modal_billing(
        sum_post_1500, rates_ok, platform_timeout_s=6840, now_utc=t_post_closed, enforce_free_credit_policy=False
    )
    res_qwin: Dict[str, Any] = {"ok": True}
    obs_qwin = apply_post_run_billing_compliance(
        res_qwin,
        billing_pre=b_pre,
        billing_post=b_post_1500,
        billing_error=None,
        observed_cost="1.60",
        container_min_cost_usd="1.57",
        auth_projected_max_usd="8.9536",
        app_id="ap-qwin",
        run_started_utc="2026-11-25T02:59:50Z",
        run_finished_utc="2026-11-25T03:30:10Z",
        resource_window_started_utc="2026-11-25T03:10:00Z",
        resource_window_finished_utc="2026-11-25T03:30:00Z",
        billing_report_rows=[
            {"object_id": "ap-qwin", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "4.00"},
            {"object_id": "ap-qwin", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.50"},
            {"object_id": "ap-qwin", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.50"},
        ],
    )
    assert obs_qwin == _Decimal("5.00000000")
    assert res_qwin["billing_compliance_passed"] is True
    assert res_qwin["billing_compliance_status"] == "verified_zero_billed_attributed_credit_only"
    assert res_qwin["billing_resource_window_source"] == "attested_start_to_client_return"


def test_s2_r17_regressions_cycle_rollover_partial_breakdown_opposing_replay_exact_fraction_and_shutdown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exhaustive regressions for S2-R17 P0-1..P0-4 and P1 #2:
      1. P0-1 (billing cycle rollover): a December cycle-to-date summary MUST NEVER clear a November run
         even with positive closed-hour same-app rows and zero billed/plan cost (retains HOLD and
         preserves credible same-app charges)!
      2. P0-2 (partial breakdown lower bound): post-run `deployed_apps="31"` with malformed `ephemeral_apps`
         and `metered_cost` MUST prove cycle compute >= $31 (> $30 grant) and workspace delta >= $15.25+,
         yielding `hold_credit_only_policy_violation` and `configured_grant_exceeded=True`!
      3. P0-3 (opposing replay monotonic adverse-evidence join):
         - Replaying `($8.9536, hold_credit_only_policy_violation)` onto finalized `($8.95361, verified)`
           MUST persist `hold_credit_only_policy_violation` under the lock (blocking subsequent preflight
           admission!) BEFORE raising on the lower cost!
         - Replaying `($12.01, hold_cumulative_budget_ceiling_exceeded)` onto finalized `($8.9536,
           hold_credit_only_policy_violation)` MUST record `$12.01` + `cumulative_budget_exceeded=True`
           while retaining `hold_credit_only_policy_violation`!
      4. P0-4 (exact rational quote arithmetic): rate `"4.73684210526315789473684210527"` for 114 min
         (`6840s`) has exact quote `$9.000000000000000000000000000013 > $9.00` and ceiling `$9.0001`,
         and MUST be rejected at admission!
      5. P1 #2: `IsolatedAppWorldPool.close()` raises when a worker stub survives SIGKILL (retaining handle),
         and `load_real_appworld_tasks` rejects unknown splits BEFORE calling the provider!
    """
    import datetime as _dt
    from decimal import Decimal as _Decimal
    from gateaudit.spend_guard import parse_post_run_modal_billing_best_effort

    auth_a = "f" * 64
    rates_ok = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    t_pre_nov = _dt.datetime(2026, 11, 26, 3, 55, 0, tzinfo=_dt.timezone.utc)
    sum_pre_nov = {
        "metered_cost": "15.80957877", "billed_cost": "0E-8",
        "adjustments": {"credits": "-15.75000000", "plan_cost": "0E-8", "free_storage": "-0.04741392", "network_egress_allowance": "-0.01216485"},
        "metered_cost_breakdown": {"ephemeral_apps": "15.73951148", "deployed_apps": "0.01014081"},
    }
    b_pre_nov = parse_and_validate_modal_billing(sum_pre_nov, rates_ok, platform_timeout_s=6840, now_utc=t_pre_nov)

    # 1. P0-1: December 3 summary MUST NOT clear a November 26 run!
    t_post_dec = _dt.datetime(2026, 12, 3, 12, 0, 0, tzinfo=_dt.timezone.utc)
    sum_post_dec = {
        "metered_cost": "24.76957877", "billed_cost": "0E-8",
        "adjustments": {"credits": "-24.71000000", "plan_cost": "0E-8", "free_storage": "-0.04741392", "network_egress_allowance": "-0.01216485"},
        "metered_cost_breakdown": {"ephemeral_apps": "24.69951148", "deployed_apps": "0.01014081"},
    }
    b_post_dec = parse_and_validate_modal_billing(
        sum_post_dec, rates_ok, platform_timeout_s=6840, now_utc=t_post_dec, enforce_free_credit_policy=False
    )
    res_roll: Dict[str, Any] = {"ok": True}
    obs_roll = apply_post_run_billing_compliance(
        res_roll,
        billing_pre=b_pre_nov,
        billing_post=b_post_dec,
        billing_error=None,
        observed_cost="8.64",
        container_min_cost_usd="8.6394",
        auth_projected_max_usd="8.9536",
        app_id="ap-nov26",
        run_started_utc="2026-11-26T04:05:00Z",
        run_finished_utc="2026-11-26T05:55:00Z",
        billing_report_rows=[
            {"object_id": "ap-nov26", "interval_start": "2026-11-26T04:00:00", "resource": "H100", "cost": "3.60"},
            {"object_id": "ap-nov26", "interval_start": "2026-11-26T04:00:00", "resource": "CPU", "cost": "0.35"},
            {"object_id": "ap-nov26", "interval_start": "2026-11-26T04:00:00", "resource": "Memory", "cost": "0.38"},
            {"object_id": "ap-nov26", "interval_start": "2026-11-26T05:00:00", "resource": "H100", "cost": "3.60"},
            {"object_id": "ap-nov26", "interval_start": "2026-11-26T05:00:00", "resource": "CPU", "cost": "0.35"},
            {"object_id": "ap-nov26", "interval_start": "2026-11-26T05:00:00", "resource": "Memory", "cost": "0.38"},
        ],
    )
    assert res_roll["billing_cycle_rollover_detected"] is True
    assert res_roll["billing_compliance_passed"] is False
    assert res_roll["billing_compliance_status"] == "hold_unposted_or_unattributable_post_run_billing"
    assert _Decimal(res_roll["billing_attributed_app_cost_exact"]) == _Decimal("8.66")
    assert obs_roll == _Decimal("8.9536")

    # 2. P0-2: Post-run `deployed_apps="31"` with malformed `ephemeral_apps` & `metered_cost` (billed/plan=0)
    #    MUST preserve lower bound >= $31 (> $30 grant) AND workspace compute delta >= $15.25034771!
    raw_partial_31 = {
        "metered_cost": "MALFORMED_METERED",
        "billed_cost": "0E-8",
        "adjustments": {"credits": "-15.75000000", "plan_cost": "0E-8", "free_storage": "0E-8", "network_egress_allowance": "0E-8"},
        "metered_cost_breakdown": {"ephemeral_apps": "MALFORMED_EPH", "deployed_apps": "31"},
    }
    post_p31, err_p31 = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_partial_31,
        summary_queried_utc="2026-11-26T06:10:00Z",
        rates_obj=rates_ok,
    )
    assert post_p31 is not None and err_p31 is not None
    assert _Decimal(post_p31["compute_metered_lower_bound_exact"]) == _Decimal("31")
    res_p31: Dict[str, Any] = {"ok": True}
    obs_p31 = apply_post_run_billing_compliance(
        res_p31,
        billing_pre=b_pre_nov,
        billing_post=post_p31,
        billing_error=err_p31,
        observed_cost="4.0",
        auth_projected_max_usd="8.9536",
        app_id="ap-p31",
        run_started_utc="2026-11-26T04:05:00Z",
        run_finished_utc="2026-11-26T05:55:00Z",
        billing_report_rows=[],
    )
    assert res_p31["billing_compliance_passed"] is False
    assert res_p31["billing_compliance_status"] == "hold_credit_only_policy_violation"
    assert res_p31["billing_post_run_configured_grant_exceeded"] is True
    assert obs_p31 == _Decimal("15.25034771")
    assert res_p31["budget_ceiling_exceeded"] is True

    # 3. P0-3: Opposing replays MUST NEVER discard adverse evidence (new hard HOLD OR higher cost)!
    g_opp = tmp_path / "r17_opposing"
    g_opp.mkdir()
    l_opp = g_opp / "ledger.json"
    bootstrap_spend_ledger(ledger_path=l_opp, guard_root=g_opp)
    t_opp_0 = _dt.datetime(2026, 11, 26, 5, 0, 0, tzinfo=_dt.timezone.utc)
    reserve_path_d_spend_slot(
        ledger_path=l_opp, guard_root=g_opp, attempt_id="att_opp_1", mode="path_d_pilot",
        platform_timeout_s=6840, projected_max_usd=8.9536, remaining_free_credit_usd=14.0,
        authority_code_sha256=auth_a, now_utc=t_opp_0,
    )
    tk_o1 = build_volume_admission_ticket(
        attempt_id="att_opp_1", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tko1_" + "o" * 24,
        authority_code_sha256=auth_a, now_utc=t_opp_0,
    )
    (g_opp / "tickets").mkdir(parents=True, exist_ok=True)
    (g_opp / "tickets" / "att_opp_1.json").write_text(json.dumps(tk_o1), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_opp, attempt_id="att_opp_1", expected_mode="path_d_pilot",
        expected_max_allocation_minutes=114, expected_ticket_token=tk_o1["ticket_token"],
        ledger_path=l_opp, expected_authority_code_sha256=auth_a, now_epoch=t_opp_0.timestamp(),
    )
    write_volume_terminal_marker(g_opp, "att_opp_1", {
        "attempt_id": "att_opp_1", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-26T05:00:00Z", "terminal_utc": "2026-11-26T05:55:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 5_000_000_000_000, "pre_commit_container_s": 5000.0, "fatal_error": None,
        "modal_app_id": "ap-att_opp_1",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    reconcile_with_owner_terminal_evidence(
        guard_root=g_opp, ledger_path=l_opp, attempt_id="att_opp_1",
        requested_status="completed_ok", observed_cost_usd="8.95361",
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=_make_verified_billing_evidence(l_opp, "att_opp_1", cost_str="8.95361", guard_root=g_opp),
        expected_authority_code_sha256=auth_a,
    )
    # 3a. Opposing lower cost ($8.9536) + NEW hard credit-policy HOLD MUST persist the HOLD before refusing decrease!
    with pytest.raises(RuntimeError, match="RECONCILE REFUSED"):
        reconcile_with_owner_terminal_evidence(
            guard_root=g_opp, ledger_path=l_opp, attempt_id="att_opp_1",
            requested_status="completed_ok", observed_cost_usd="8.9536",
            billing_status="hold_credit_only_policy_violation",
            expected_authority_code_sha256=auth_a,
        )
    led_o1 = json.loads(l_opp.read_text(encoding="utf-8"))
    assert led_o1["attempts"]["att_opp_1"]["billing_status"] == "hold_credit_only_policy_violation"
    assert led_o1["attempts"]["att_opp_1"]["reconciled_cost_usd_exact"] == "8.95361"
    # Subsequent $0.7854 preflight admission MUST now be BLOCKED by the persisted HOLD!
    with pytest.raises(RuntimeError, match="billing:hold_credit_only_policy_violation"):
        reserve_path_d_spend_slot(
            ledger_path=l_opp, guard_root=g_opp, attempt_id="att_pf_blocked_17", mode="preflight",
            platform_timeout_s=600, projected_max_usd=0.7854, remaining_free_credit_usd=10.0,
            authority_code_sha256=auth_a,
        )
    # 3b. Higher cost ($12.01) + budget HOLD onto existing credit HOLD MUST record $12.01 & keep credit HOLD!
    rec_o2 = reconcile_with_owner_terminal_evidence(
        guard_root=g_opp, ledger_path=l_opp, attempt_id="att_opp_1",
        requested_status="completed_ok", observed_cost_usd="12.01",
        billing_status="hold_cumulative_budget_ceiling_exceeded",
        expected_authority_code_sha256=auth_a,
    )
    assert rec_o2["billing_status"] == "hold_credit_only_policy_violation"
    assert rec_o2["reconciled_cost_usd_exact"] == "12.01"
    assert rec_o2["cumulative_budget_exceeded"] is True

    # 4. P0-4: 30-digit over-cap rate `4.73684210526315789473684210527` -> exact $9.000000000000000000000000000013
    #    MUST compute ceiling $9.0001 > $9.00 and be REFUSED at admission!
    over_rate_30 = "4.73684210526315789473684210527"
    to_s, r_d, q_exact, q_ceil = compute_authoritative_exposure_exact("path_d_pilot", over_rate_30)
    assert to_s == 6840
    assert q_exact == _Decimal("9.000000000000000000000000000013")
    assert q_ceil == _Decimal("9.0001")
    g_q30 = tmp_path / "r17_q30"
    g_q30.mkdir()
    l_q30 = g_q30 / "ledger.json"
    bootstrap_spend_ledger(ledger_path=l_q30, guard_root=g_q30)
    with pytest.raises(RuntimeError, match="single-run dollar ceiling"):
        reserve_path_d_spend_slot(
            ledger_path=l_q30, guard_root=g_q30, attempt_id="att_over30", mode="path_d_pilot",
            platform_timeout_s=6840, projected_max_usd=9.00,
            effective_rate_usd_hr=over_rate_30,
            remaining_free_credit_usd=14.0, authority_code_sha256=auth_a,
        )

    # 5. P1 #2: `IsolatedAppWorldPool.close()` MUST raise if a worker survives SIGKILL (retaining handle),
    #    and `load_real_appworld_tasks` MUST reject unknown splits BEFORE calling provider!
    class _SurvivingStub:
        def is_alive(self) -> bool:
            return True
        def terminate(self) -> None:
            return None
        def kill(self) -> None:
            return None
        def join(self, timeout: Optional[float] = None) -> None:
            return None

    pool_cl = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
    orig_p = pool_cl._slots[0].proc
    stub_p = _SurvivingStub()
    pool_cl._slots[0].proc = stub_p
    try:
        with pytest.raises(RuntimeError, match="could not confirm worker death"):
            pool_cl.close()
        assert pool_cl._slots[0].proc is stub_p
        assert pool_cl.unterminated_worker_slots == (0,)
    finally:
        pool_cl._slots[0].proc = orig_p
        pool_cl.close()

    # Unknown split rejected BEFORE provider lookup in `load_real_appworld_tasks`!
    fake_root = tmp_path / "fake_aw_loader"
    (fake_root / "data").mkdir(parents=True)
    provider_called = {"n": 0}
    fake_mod = types.ModuleType("appworld")
    def _boom_load(sp: str) -> List[str]:
        provider_called["n"] += 1
        return ["fam_1"]
    fake_mod.load_task_ids = _boom_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "appworld", fake_mod)
    with pytest.raises(ValueError) as exc_unk_ld:
        load_real_appworld_tasks(fake_root, "secret_split_loader_xyz", selected_families=["fam"])
    assert provider_called["n"] == 0
    assert "secret_split_loader_xyz" not in str(exc_unk_ld.value) and "redacted" in str(exc_unk_ld.value)


def test_s2_r18_regressions_json_lexemes_volume_commit_trailing_hour_dirty_worker_stage_e_and_p1s(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exhaustive regressions for S2-R18 P0-1..P0-5 and all 3 P1s at their exact production boundaries:
      1. P0-1a: Pre-run CLI query boundary preserves raw numeric JSON rate lexemes (`parse_float=str`),
         rejecting `3.9744341052631578947368421063` H100 + `0.047301` CPU + `0.008` mem (exact 114m
         quote `$9.00000000000000000000000000197`, ceil `$9.0001 > $9.00`)!
      2. P0-1b: Post-run exact rational sum `"30"` + `"1e-28"` NEVER truncates to `30` under default
         28-digit Decimal context -> triggers `configured_grant_exceeded=True` and
         `hold_credit_only_policy_violation` even with sufficient closed-hour rows!
      3. P0-2: Snapshot-backed Volume double proves `execute_spend_authority_op` (`scripts/spend_authority.py`)
         explicitly commits adverse ledger updates BEFORE re-raising `ReconcileRejectedAfterAdversePersistError`
         on BOTH lower-cost+hard-HOLD replay AND contradictory compute-status+higher-cost+hard-HOLD replay,
         and the NEXT admission after `vol.reload()` observes the persisted HOLD & refuses launch!
      4. P0-3: `pre_commit_utc=04:59:59Z` with client return `05:00:15Z` and query `05:00:30Z` NEVER drops
         `05:00Z` -> retains HOLD until `06:00Z`; pre-run summary query is timestamped before `rates`
         (Nov summary + Dec rates -> Nov) and rejects a summary query that straddles month-end!
      5. P0-4: Unkillable dirty worker (`worker_dirty=True, error=None, tgc_pass=1`) inside
         `IsolatedAppWorldPool.run_interactive_session` invalidates the cell (`status="worker_error"`,
         `tgc_pass=None`, `digest=""`) so `_require_strict_ok_binary_outcome` rejects it BEFORE checkpoint!
      6. P0-5: Stage E revealed-cell oracle contradiction (`11/12` matched, winner unchanged) preserves
         diagnostic `stage_e_live_audit_smoke.json` (`status="oracle_contradiction_failed"`) & reveal
         ledger and raises BEFORE emitting `path_d_summary.json`; whereas `all_matched=True` with a
         wrong statistical certificate does NOT trigger an oracle contradiction!
      7. P1-1a: Tighter caller cap (`$10.00`) is persisted at reserve and enforced on `check_claim_admissible`
         and `claim` when prior exposure rises to `$10.0536`!
      8. P1-1b & P1-2: `run_sealed_cohort_policy` rejects `M=2` against a 4-candidate `SGLangAppWorldBackend`,
         and a timed-out in-flight generation marks `llm_calls_outstanding=1`, `has_unknown_llm_usage=True`,
         and unknown (`None`) token totals!
    """
    import datetime as _dt
    import shutil as _shutil
    import subprocess as _subprocess
    import threading
    import time
    from decimal import Decimal as _Decimal
    from fractions import Fraction as _Fraction

    from gateaudit.appworld_pool import WorldEvalResult, WorldTimingBreakdown
    from gateaudit.harnesses import (
        HarnessConfig,
        compute_harness_roster_sha256,
        make_default_full_harnesses,
        make_default_p1_harnesses,
    )
    from gateaudit.live_sglang import BranchExecutionTrace, _require_strict_ok_binary_outcome, run_single_live_cell
    from gateaudit.runner import run_sealed_cohort_policy
    from gateaudit.spend_guard import (
        ReconcileRejectedAfterAdversePersistError,
        apply_post_run_billing_compliance,
        bootstrap_spend_ledger,
        claim_volume_admission_ticket,
        compute_authoritative_exposure_exact,
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        query_pre_run_modal_billing_summary_and_rates,
        reconcile_with_owner_terminal_evidence,
        reserve_path_d_spend_slot,
        verify_attempt_admissible_for_claim,
        write_volume_terminal_marker,
    )

    auth_a = "c" * 64

    # --- 1. P0-1a: Raw numeric JSON lexemes through pre-run CLI query boundary ---
    raw_sum_ok = json.dumps(
        {
            "metered_cost": "10.00000000",
            "billed_cost": "0E-8",
            "adjustments": {
                "credits": "-10.00000000",
                "plan_cost": "0E-8",
                "free_storage": "0E-8",
                "network_egress_allowance": "0E-8",
            },
            "metered_cost_breakdown": {"ephemeral_apps": "10.00000000", "deployed_apps": "0E-8"},
        }
    )
    # Raw JSON numbers (NOT quoted strings!): float64 would round this DOWN so 114m quote <= 9.0000!
    raw_rates_over_num = (
        '{"gpu_hour_cost_h100": 3.9744341052631578947368421063, '
        '"cpu_hour_cost": 0.047301, "mem_gib_hour_cost": 0.008}'
    )

    def _fake_check_output_lexeme(cmd: list[str], **kwargs: Any) -> str:
        if cmd[:3] == ["modal", "billing", "summary"]:
            return raw_sum_ok
        if cmd[:3] == ["modal", "billing", "rates"]:
            return raw_rates_over_num
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr(_subprocess, "check_output", _fake_check_output_lexeme)
    b_pre_lex = query_pre_run_modal_billing_summary_and_rates(
        platform_timeout_s=6840, container_cpu=8.0, container_mem_mib=49152, credit_grant_usd=30.0
    )
    all_in_exact_str = b_pre_lex["rates_usd_per_hr"]["container_all_in_exact"]
    t_s_lex, _, exact_q_lex, ceil_q_lex = compute_authoritative_exposure_exact("path_d_pilot", all_in_exact_str)
    assert t_s_lex == 6840
    assert _Fraction(exact_q_lex) > _Fraction(9, 1)
    assert ceil_q_lex == _Decimal("9.0001")
    g_lex = tmp_path / "g_lex"
    l_lex = g_lex / "ledger.json"
    bootstrap_spend_ledger(ledger_path=l_lex, guard_root=g_lex)
    with pytest.raises(RuntimeError, match="single-run dollar ceiling"):
        reserve_path_d_spend_slot(
            ledger_path=l_lex,
            guard_root=g_lex,
            attempt_id="att_lex_over",
            mode="path_d_pilot",
            platform_timeout_s=6840,
            projected_max_usd=ceil_q_lex,
            effective_rate_usd_hr=all_in_exact_str,
            remaining_free_credit_usd=b_pre_lex["remaining_free_credit_exact"],
            authority_code_sha256=auth_a,
        )

    # --- 2. P0-1b: Post-run string components "30" + "1e-28" MUST exceed $30 grant ---
    rates_ok = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    t_pre = _dt.datetime(2026, 11, 25, 2, 0, 0, tzinfo=_dt.timezone.utc)
    b_pre_std = parse_and_validate_modal_billing(
        json.loads(raw_sum_ok), rates_ok, platform_timeout_s=6840, now_utc=t_pre
    )
    sum_post_30_eps = {
        "metered_cost": "30.0000000000000000000000000001",
        "billed_cost": "0E-8",
        "adjustments": {
            "credits": "-30.00000000",
            "plan_cost": "0E-8",
            "free_storage": "0E-8",
            "network_egress_allowance": "0E-8",
        },
        "metered_cost_breakdown": {"ephemeral_apps": "30", "deployed_apps": "1e-28"},
    }
    b_post_30_eps, err_30_eps = parse_post_run_modal_billing_best_effort(
        summary_obj=sum_post_30_eps,
        summary_queried_utc="2026-11-25T05:05:00Z",
        summary_started_utc="2026-11-25T05:04:59Z",
        rates_obj=rates_ok,
    )
    assert err_30_eps is None and b_post_30_eps is not None
    assert _Fraction(b_post_30_eps["compute_metered_exact"]) == _Fraction(30, 1) + _Fraction(1, 10**28)
    res_30_eps: Dict[str, Any] = {"ok": True}
    apply_post_run_billing_compliance(
        res_30_eps,
        billing_pre=b_pre_std,
        billing_post=b_post_30_eps,
        billing_error=err_30_eps,
        observed_cost="4.00",
        container_min_cost_usd="3.50",
        auth_projected_max_usd="8.9536",
        app_id="ap-30eps",
        run_started_utc="2026-11-25T03:00:00Z",
        run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=[
            {"object_id": "ap-30eps", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "3.20"},
            {"object_id": "ap-30eps", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.30"},
            {"object_id": "ap-30eps", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.20"},
        ],
    )
    assert res_30_eps["billing_post_run_configured_grant_exceeded"] is True
    assert res_30_eps["billing_compliance_passed"] is False
    assert res_30_eps["billing_compliance_status"] == "hold_credit_only_policy_violation"

    # --- 3. P0-2: Snapshot-backed Volume double verifies commit() before re-raise on rejected reconcile ---
    class _SnapshotVolumeDouble:
        """Simulates Modal Volume semantics: `reload()` wipes uncommitted local writes back to last `commit()`."""

        def __init__(self, mount_dir: pathlib.Path, backing_dir: pathlib.Path) -> None:
            self.mount_dir = mount_dir
            self.backing_dir = backing_dir
            self.mount_dir.mkdir(parents=True, exist_ok=True)
            self.backing_dir.mkdir(parents=True, exist_ok=True)
            self.commits = 0
            self.reloads = 0

        def reload(self) -> None:
            self.reloads += 1
            if self.mount_dir.exists():
                _shutil.rmtree(self.mount_dir)
            _shutil.copytree(self.backing_dir, self.mount_dir)

        def commit(self) -> None:
            self.commits += 1
            if self.backing_dir.exists():
                _shutil.rmtree(self.backing_dir)
            _shutil.copytree(self.mount_dir, self.backing_dir)

    def _run_vol_case(case_name: str, replay_status: str, replay_cost: str) -> Dict[str, Any]:
        vol = _SnapshotVolumeDouble(tmp_path / f"{case_name}_mnt", tmp_path / f"{case_name}_bak")
        gr = vol.mount_dir / "spend_guard"
        lp = gr / "account_spend_ledger.json"
        now_sim = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
        pre_q_iso = "2026-11-25T02:59:30Z"
        boot_res = execute_spend_authority_op(vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="bootstrap")
        empty_rev_sha = boot_res["ledger_state_sha256"]
        raw_pre_v1, raw_rates_v1 = _make_raw_pre_snapshot("14.23")
        execute_spend_authority_op(
            vol=vol,
            guard_root=gr,
            account_ledger=lp,
            authority_sha=auth_a,
            op="reserve",
            attempt_id="att_v1",
            mode="path_d_pilot",
            max_allocation_minutes=114,
            remaining_free_credit_usd="14.23",
            caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124",
            ticket_token="tok_vol_case_1234567890",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc=pre_q_iso,
            billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=empty_rev_sha,
            billing_pre_raw_summary=raw_pre_v1,
            billing_pre_rates=raw_rates_v1,
            now_utc=now_sim,
        )
        execute_spend_authority_op(
            vol=vol,
            guard_root=gr,
            account_ledger=lp,
            authority_sha=auth_a,
            op="claim",
            attempt_id="att_v1",
            mode="path_d_pilot",
            max_allocation_minutes=114,
            ticket_token="tok_vol_case_1234567890",
            expected_authority_code_sha256=auth_a,
            modal_app_id="ap-att_v1",
            now_utc=now_sim,
        )
        # Simulate GPU container writing terminal marker + committing Volume
        write_volume_terminal_marker(
            gr,
            "att_v1",
            {
                "attempt_id": "att_v1",
                "mode": "path_d_pilot",
                "owner_claimed": True,
                "alloc_start_utc": "2026-11-25T03:00:00Z",
                "terminal_utc": "2026-11-25T04:00:00Z",
                "ok": True,
                "driver_rc": 0,
                "driver_timed_out": False,
                "final_summary_present": True,
                "pre_commit_container_ns": 6_000_000_000_000,
                "pre_commit_container_s": 6000.0,
                "fatal_error": None,
                "modal_app_id": "ap-att_v1",
                "driver_pg_verified_dead": True,
                "sglang_pg_verified_dead": True,
                "teardown_error": None,
            },
        )
        vol.commit()
        execute_spend_authority_op(
            vol=vol,
            guard_root=gr,
            account_ledger=lp,
            authority_sha=auth_a,
            op="reconcile",
            attempt_id="att_v1",
            requested_status="completed_ok",
            observed_cost_usd="8.95361",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=_make_verified_billing_evidence(lp, "att_v1", cost_str="8.95361", guard_root=gr),
            now_utc=_dt.datetime(2026, 11, 25, 5, 1, 0, tzinfo=_dt.timezone.utc),
        )
        commits_before = vol.commits
        with pytest.raises(ReconcileRejectedAfterAdversePersistError):
            execute_spend_authority_op(
                vol=vol,
                guard_root=gr,
                account_ledger=lp,
                authority_sha=auth_a,
                op="reconcile",
                attempt_id="att_v1",
                requested_status=replay_status,
                observed_cost_usd=replay_cost,
                expected_authority_code_sha256=auth_a,
                billing_status="hold_credit_only_policy_violation",
            )
        assert vol.commits == commits_before + 1
        # Next operation starts with `vol.reload()` and MUST observe the committed HOLD and block launch!
        st_after = execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="status"
        )
        with pytest.raises(RuntimeError, match="billing HOLD|unresolved"):
            execute_spend_authority_op(
                vol=vol,
                guard_root=gr,
                account_ledger=lp,
                authority_sha=auth_a,
                op="reserve",
                attempt_id="att_v2",
                mode="preflight",
                max_allocation_minutes=10,
                remaining_free_credit_usd="14.23",
                caller_budget_cap_usd=11.50,
                observed_all_in_rate_usd_hr="4.7124",
                ticket_token="tok_vol_case_2345678901",
                expected_authority_code_sha256=auth_a,
                billing_pre_queried_utc=pre_q_iso,
                billing_pre_cycle_month="2026-11",
                billing_pre_ledger_state_sha256=st_after["ledger_state_sha256"],
                billing_pre_raw_summary=raw_pre_v1,
                billing_pre_rates=raw_rates_v1,
                now_utc=now_sim,
            )
        return st_after["ledger"]["attempts"]["att_v1"]

    row_lower_hold = _run_vol_case("vol_lower_hold", "completed_ok", "8.9536")
    assert row_lower_hold["status"] == "completed_ok"
    assert row_lower_hold["reconciled_cost_usd_exact"] == "8.95361"
    assert row_lower_hold["billing_status"] == "hold_credit_only_policy_violation"

    row_status_hold = _run_vol_case("vol_status_hold", "failed_verified_stopped", "12.01")
    assert row_status_hold["status"] == "completed_ok"  # Finalized compute status stayed immutable!
    assert row_status_hold["reconciled_cost_usd_exact"] == "12.01"
    assert row_status_hold["cumulative_budget_exceeded"] is True
    assert row_status_hold["billing_status"] == "hold_credit_only_policy_violation"

    # --- 4. P0-3: Trailing client hour after `pre_commit_utc` + pre-run summary timestamp & month-end straddle ---
    sum_post_15 = {
        "metered_cost": "15.00000000",
        "billed_cost": "0E-8",
        "adjustments": {
            "credits": "-15.00000000",
            "plan_cost": "0E-8",
            "free_storage": "0E-8",
            "network_egress_allowance": "0E-8",
        },
        "metered_cost_breakdown": {"ephemeral_apps": "15.00000000", "deployed_apps": "0E-8"},
    }
    b_post_050030, err_050030 = parse_post_run_modal_billing_best_effort(
        summary_obj=sum_post_15,
        summary_queried_utc="2026-11-25T05:00:30Z",
        summary_started_utc="2026-11-25T05:00:29Z",
        rates_obj=rates_ok,
    )
    assert err_050030 is None and b_post_050030 is not None
    res_trail: Dict[str, Any] = {"ok": True}
    apply_post_run_billing_compliance(
        res_trail,
        billing_pre=b_pre_std,
        billing_post=b_post_050030,
        billing_error=None,
        observed_cost="4.00",
        container_min_cost_usd="3.50",
        auth_projected_max_usd="8.9536",
        app_id="ap-trail",
        run_started_utc="2026-11-25T04:10:00Z",
        run_finished_utc="2026-11-25T05:00:15Z",
        resource_window_started_utc="2026-11-25T04:10:05Z",
        resource_window_finished_utc="2026-11-25T04:59:59Z",  # pre_commit_utc before 05:00Z return!
        billing_report_rows=[
            {"object_id": "ap-trail", "interval_start": "2026-11-25T04:00:00", "resource": "H100", "cost": "4.00"},
            {"object_id": "ap-trail", "interval_start": "2026-11-25T04:00:00", "resource": "CPU", "cost": "0.50"},
            {"object_id": "ap-trail", "interval_start": "2026-11-25T04:00:00", "resource": "Memory", "cost": "0.50"},
        ],
    )
    assert res_trail["billing_compliance_passed"] is False
    assert res_trail["billing_compliance_status"] == "hold_unposted_or_unattributable_post_run_billing"
    assert "still open" in (res_trail.get("billing_compliance_reason") or "")

    # Pre-run summary dated BEFORE rates call + month-end straddle rejected!
    import gateaudit.spend_guard as _sg

    class _SeqDateTime(_dt.datetime):
        _seq: list[_dt.datetime] = []

        @classmethod
        def now(cls, tz: Any = None) -> _dt.datetime:
            return cls._seq.pop(0)

    def _fake_cli_straddle(cmd: list[str], **kwargs: Any) -> str:
        if cmd[:3] == ["modal", "billing", "summary"]:
            return raw_sum_ok
        if cmd[:3] == ["modal", "billing", "rates"]:
            return json.dumps(rates_ok)
        raise AssertionError(cmd)

    monkeypatch.setattr(_subprocess, "check_output", _fake_cli_straddle)
    # Nov 29 summary (within Nov), Dec 1 rates -> dated Nov 29 (`billing_cycle_month == "2026-11"`)!
    _SeqDateTime._seq = [
        _dt.datetime(2026, 11, 29, 23, 59, 58, tzinfo=_dt.timezone.utc),
        _dt.datetime(2026, 11, 29, 23, 59, 59, tzinfo=_dt.timezone.utc),
    ]
    monkeypatch.setattr(_sg.datetime, "datetime", _SeqDateTime)
    b_nov = query_pre_run_modal_billing_summary_and_rates(
        platform_timeout_s=600, enforce_free_credit_policy=True
    )
    assert b_nov["billing_cycle_month"] == "2026-11"
    # Summary ITSELF straddling Nov 30 -> Dec 1 -> MUST be rejected!
    _SeqDateTime._seq = [
        _dt.datetime(2026, 11, 30, 23, 59, 59, tzinfo=_dt.timezone.utc),
        _dt.datetime(2026, 12, 1, 0, 0, 1, tzinfo=_dt.timezone.utc),
    ]
    with pytest.raises(RuntimeError, match="straddled UTC month-end"):
        query_pre_run_modal_billing_summary_and_rates(
            platform_timeout_s=600, enforce_free_credit_policy=False
        )
    monkeypatch.undo()

    # --- 5. P0-4: Unkillable dirty worker inside run_interactive_session invalidates cell before Stage D ---
    class _SurvivingStubR18:
        def is_alive(self) -> bool:
            return True

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            return None

        def join(self, timeout: Optional[float] = None) -> None:
            return None

    pool_dirty = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
    slot0 = pool_dirty._slots[0]
    orig_proc0 = slot0.proc
    orig_recv = pool_dirty._recv_before_deadline
    surv_stub = _SurvivingStubR18()

    def _inject_dirty_eval(slot: Any, deadline: float) -> Tuple[str, Any]:
        st_r, msg_r = orig_recv(slot, deadline)
        if st_r == "ok" and isinstance(msg_r, dict) and msg_r.get("type") == "eval_result":
            # Simulate fd-drift `worker_dirty=True` with `error=None, tgc_pass=1` AND unkillable worker!
            msg_r = dict(msg_r)
            msg_r["worker_dirty"] = True
            msg_r["error"] = None
            msg_r["tgc_pass"] = 1
            slot.proc = surv_stub
        return st_r, msg_r

    pool_dirty._recv_before_deadline = _inject_dirty_eval  # type: ignore[method-assign]
    try:
        eval_dirty = pool_dirty.run_interactive_session(
            slot_index=0,
            task_id="dirty_r18_1",
            experiment_name="exp_dirty_r18",
            step_callback=lambda step_idx, last_out, last_ok=True: None,
            max_steps=3,
            step_timeout_s=5.0,
            receive_step_status=True,
        )
        assert eval_dirty.status == "worker_error"
        assert eval_dirty.tgc_pass is None
        assert eval_dirty.digest == ""
        assert slot0.quarantined is True
        assert slot0.proc is surv_stub
        tr_dirty = BranchExecutionTrace(
            harness_name="S0_anchor_v3",
            task_id="dirty_r18_1",
            eval_result=eval_dirty,
            prompt_token_hashes=(),
            completion_token_hashes=(),
            completion_token_counts=(),
            assistant_outputs=(),
            actions=(),
            tool_outputs=(),
            step_statuses=(),
            terminal_reason="agent_done",
            llm_calls_attributed=0,
            prompt_tokens_total=0,
            completion_tokens_total=0,
            kv_cached_tokens_total=0,
            llm_simulated_or_wall_ms=0.0,
            summarizer_calls=0,
            summarizer_prompt_tokens=0,
            summarizer_completion_tokens=0,
            summarizer_wall_ms=0.0,
            compaction_events=(),
            fork_step=None,
            fork_replay_issued=0,
            fork_replay_completed=0,
            fork_replay_verified=0,
            fork_replay_ms=0.0,
        )
        with pytest.raises(RuntimeError, match="Non-OK"):
            _require_strict_ok_binary_outcome(tr_dirty, expected_digest_kind=None)
    finally:
        slot0.proc = orig_proc0
        pool_dirty.close()

    # --- 6. P0-5: Stage E revealed-cell oracle contradiction fails scientific validation ---
    # Construct a 3-task x 4-candidate backend where cell (0, 3) (nonwinner) disagrees with reference,
    # leaving winner=0 and winner utility unchanged (11/12 matched, all_matched=False)!
    import scripts.h100_driver as _h100_drv

    tasks_3 = tuple(make_synthetic_appworld_split("dev")[:3])
    s_full_4 = make_default_full_harnesses()
    s_p1_4 = make_default_p1_harnesses()
    s_full_sha = compute_harness_roster_sha256(s_full_4)
    # Reference outcomes: candidate 0 gets 3/3, candidate 1..3 get 0/3; flip cell (0, 3) to 1 in live!
    ref_map_3x4 = {(i, c): (1 if c == 0 else 0) for i in range(3) for c in range(4)}
    live_map_3x4 = dict(ref_map_3x4)
    live_map_3x4[(0, 3)] = 1  # Nonwinner cell flip -> winner=0 unchanged, but 11/12 matched!
    # Verify via SGLangAppWorldBackend.revealed_cell_reference_agreement + Stage E gate logic
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite") as pool_e:
        mock_tok_e = MockTestTokenizer()
        cli_e = SGLangHTTPClient("http://127.0.0.1:1", vocab_size=mock_tok_e.vocab_size)
        be_e = SGLangAppWorldBackend(
            pool=pool_e,
            tokenizer=mock_tok_e,
            llm_client=cli_e,
            regime="A_same_oracle_deterministic",
            full_harnesses=s_full_4,
            p1_harnesses=s_p1_4,
            reveal_ledger_path=tmp_path / "stage_e_ledger_p05.json",
            reference_outcomes=ref_map_3x4,
        )

        # Monkeypatch `_run_cells_work_conserving` to return deterministic `live_map_3x4` cells
        def _stub_run_cells(
            tasks_in: Tuple[TaskDescriptor, ...],
            coords: List[Tuple[int, int]],
            harnesses_in: Tuple[HarnessConfig, ...],
            prefix: str,
        ) -> List[Tuple[int, int, BranchExecutionTrace, Dict[str, int]]]:
            out_c: List[Tuple[int, int, BranchExecutionTrace, Dict[str, int]]] = []
            for i_c, c_c in coords:
                val_c = live_map_3x4[(i_c, c_c)]
                ev_c = WorldEvalResult(
                    tasks_in[i_c].task_id,
                    f"{prefix}_{i_c}_{c_c}",
                    "ok",
                    val_c,
                    True,
                    f"dig_{i_c}_{c_c}_{val_c}",
                    "local_sqlite_state_v2",
                    1,
                    1,
                    (),
                    False,
                    None,
                    WorldTimingBreakdown(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
                    123,
                )
                tr_c = BranchExecutionTrace(
                    harnesses_in[c_c].name,
                    tasks_in[i_c].task_id,
                    ev_c,
                    ("p",),
                    ("c",),
                    (2,),
                    ("DONE",),
                    (),
                    (),
                    (),
                    "agent_done",
                    1,
                    10,
                    2,
                    0,
                    1.0,
                    0,
                    0,
                    0,
                    0.0,
                    (),
                    None,
                    0,
                    0,
                    0,
                    0.0,
                )
                out_c.append((i_c, c_c, tr_c, {"prompt_tokens": 10, "cached_tokens": 0}))
            return out_c

        be_e._run_cells_work_conserving = _stub_run_cells  # type: ignore[method-assign]
        rec_e = run_sealed_cohort_policy(
            cohort_id="dev_p05_contradiction",
            tasks=tasks_3,
            M=4,
            tie_ranks=(0, 1, 2, 3),
            regime="A_same_oracle_deterministic",
            policy_arm="fixed_row_poll",
            backend=be_e,
            harness_roster_sha256=s_full_sha,
            b_cells=12,
            audit_seed_provider=lambda _r: 42,
            evaluate_reference=True,
        )
        assert rec_e.oracle_correct_vs_cohort_winner is True  # Winner unchanged!
        agree_e = be_e.revealed_cell_reference_agreement()
        assert agree_e["revealed_cells_checked"] == 12
        assert agree_e["mismatched_cells"] == 1
        assert agree_e["all_matched"] is False
        # Exercise production Stage E validation boundary directly (`_finalize_and_validate_stage_e`):
        # 1) Contradicted revealed cell (`all_matched=False`, even with unchanged winner) MUST persist
        #    diagnostic receipt with `status="oracle_contradiction_failed"` and raise BEFORE summary!
        stage_e_bad_dir = tmp_path / "stage_e_bad"
        stage_e_bad_dir.mkdir(parents=True, exist_ok=True)
        stage_e_bad_payload = {
            "status": "oracle_contradiction_failed",
            "exact_winner_match_vs_separate_reference": rec_e.oracle_correct_vs_cohort_winner,
            "same_oracle_revealed_cell_validation_passed": agree_e["all_matched"],
            "revealed_cell_reference_agreement": agree_e,
        }
        with pytest.raises(RuntimeError, match="Stage E fixed-oracle contradiction"):
            _h100_drv._finalize_and_validate_stage_e(stage_e_bad_payload, stage_e_bad_dir)
        saved_bad = json.loads((stage_e_bad_dir / "stage_e_live_audit_smoke.json").read_text(encoding="utf-8"))
        assert saved_bad["status"] == "oracle_contradiction_failed"
        assert saved_bad["revealed_cell_reference_agreement"]["mismatched_cells"] == 1
        # 2) Valid statistical miss (`exact_winner_match_vs_separate_reference=False`) when ALL
        #    revealed cells match (`all_matched=True`) MUST NOT raise an oracle contradiction!
        stage_e_stat_dir = tmp_path / "stage_e_stat_miss"
        stage_e_stat_dir.mkdir(parents=True, exist_ok=True)
        _h100_drv._finalize_and_validate_stage_e(
            {
                "status": "measured",
                "exact_winner_match_vs_separate_reference": False,
                "same_oracle_revealed_cell_validation_passed": True,
                "revealed_cell_reference_agreement": {
                    "available": True,
                    "revealed_cells_checked": 12,
                    "revealed_cells_matched": 12,
                    "mismatched_cells": 0,
                    "all_matched": True,
                },
            },
            stage_e_stat_dir,
        )
        assert (stage_e_stat_dir / "stage_e_live_audit_smoke.json").is_file()

        # --- 8a. P1-1b: M=2 against 4-candidate SGLangAppWorldBackend MUST be rejected! ---
        with pytest.raises(ValueError, match="harness_roster_size"):
            run_sealed_cohort_policy(
                cohort_id="dev_bad_m2",
                tasks=tasks_3,
                M=2,
                tie_ranks=(0, 1),
                regime="A_same_oracle_deterministic",
                policy_arm="fixed_row_poll",
                backend=be_e,
                harness_roster_sha256=s_full_sha,
                b_cells=2,
                audit_seed_provider=lambda _r: 42,
            )

    # --- 7. P1-1a: Tighter caller cap ($10.00) retained across reserve -> check_claim_admissible & claim ---
    g_cap = tmp_path / "g_cap"
    l_cap = g_cap / "ledger.json"
    bootstrap_spend_ledger(ledger_path=l_cap, guard_root=g_cap)
    t_cap_0 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
    t_cap_settle = _dt.datetime(2026, 11, 25, 4, 1, 0, tzinfo=_dt.timezone.utc)
    t_cap_next = _dt.datetime(2026, 11, 25, 4, 5, 0, tzinfo=_dt.timezone.utc)
    # First attempt: preflight finalized at $0.7854 (verified)
    reserve_path_d_spend_slot(
        ledger_path=l_cap,
        guard_root=g_cap,
        attempt_id="att_cap_1",
        mode="preflight",
        platform_timeout_s=600,
        projected_max_usd=0.7854,
        effective_rate_usd_hr="4.7124",
        remaining_free_credit_usd="14.23",
        caller_budget_cap_usd=10.00,
        authority_code_sha256=auth_a,
        now_utc=t_cap_0,
    )
    (g_cap / "tickets").mkdir(parents=True, exist_ok=True)
    _atomic_t1 = build_volume_admission_ticket(
        attempt_id="att_cap_1",
        mode="preflight",
        max_allocation_minutes=10,
        platform_timeout_s=600,
        projected_max_usd=0.7854,
        ticket_token="tok_cap1_1234567890",
        authority_code_sha256=auth_a,
        caller_budget_cap_usd=10.00,
        now_utc=t_cap_0,
    )
    (g_cap / "tickets" / "att_cap_1.json").write_text(json.dumps(_atomic_t1), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_cap,
        attempt_id="att_cap_1",
        expected_mode="preflight",
        expected_max_allocation_minutes=10,
        expected_ticket_token="tok_cap1_1234567890",
        ledger_path=l_cap,
        expected_authority_code_sha256=auth_a,
        now_epoch=t_cap_0.timestamp(),
    )
    write_volume_terminal_marker(
        g_cap,
        "att_cap_1",
        {
            "attempt_id": "att_cap_1",
            "mode": "preflight",
            "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T03:00:00Z",
            "terminal_utc": "2026-11-25T03:10:00Z",
            "ok": True,
            "driver_rc": 0,
            "driver_timed_out": False,
            "final_summary_present": True,
            "pre_commit_container_ns": 500_000_000_000,
            "pre_commit_container_s": 500.0,
            "fatal_error": None,
            "modal_app_id": "ap-att_cap_1",
            "driver_pg_verified_dead": True,
            "sglang_pg_verified_dead": True,
            "teardown_error": None,
        },
    )
    reconcile_with_owner_terminal_evidence(
        guard_root=g_cap,
        ledger_path=l_cap,
        attempt_id="att_cap_1",
        requested_status="completed_ok",
        observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=_make_verified_billing_evidence(l_cap, "att_cap_1", cost_str="0.7854", guard_root=g_cap),
        now_utc=t_cap_settle,
    )
    # Reserve second attempt under tighter caller cap $10.00 ($0.7854 + $8.9536 = $9.7390 <= $10.00 -> allowed!)
    reserve_path_d_spend_slot(
        ledger_path=l_cap,
        guard_root=g_cap,
        attempt_id="att_cap_2",
        mode="path_d_pilot",
        platform_timeout_s=6840,
        projected_max_usd=8.9536,
        effective_rate_usd_hr="4.7124",
        remaining_free_credit_usd="14.23",
        caller_budget_cap_usd=10.00,
        authority_code_sha256=auth_a,
        now_utc=t_cap_next,
    )
    _atomic_t2 = build_volume_admission_ticket(
        attempt_id="att_cap_2",
        mode="path_d_pilot",
        max_allocation_minutes=114,
        platform_timeout_s=6840,
        projected_max_usd=8.9536,
        ticket_token="tok_cap2_1234567890",
        authority_code_sha256=auth_a,
        caller_budget_cap_usd=10.00,
        now_utc=t_cap_next,
    )
    (g_cap / "tickets" / "att_cap_2.json").write_text(json.dumps(_atomic_t2), encoding="utf-8")
    # Intervening late billing evidence raises att_cap_1 from $0.7854 -> $1.10 (total = $10.0536 > $10.00, <= $11.50!)
    ev_cap_late = _make_verified_billing_evidence(l_cap, "att_cap_1", cost_str="1.10", guard_root=g_cap)
    ev_cap_late["billing_post"]["queried_started_utc"] = "2026-11-25T04:04:00Z"
    ev_cap_late["billing_post"]["queried_utc"] = "2026-11-25T04:04:05Z"
    reconcile_with_owner_terminal_evidence(
        guard_root=g_cap,
        ledger_path=l_cap,
        attempt_id="att_cap_1",
        requested_status="completed_ok",
        observed_cost_usd="1.10",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_cap_late,
        now_utc=t_cap_next,
    )
    with pytest.raises(RuntimeError, match="cumulative ceiling"):
        verify_attempt_admissible_for_claim(
            guard_root=g_cap,
            ledger_path=l_cap,
            attempt_id="att_cap_2",
            expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114,
            expected_ticket_token="tok_cap2_1234567890",
            expected_authority_code_sha256=auth_a,
            now_epoch=t_cap_next.timestamp(),
        )
    with pytest.raises(RuntimeError, match="cumulative ceiling"):
        claim_volume_admission_ticket(
            guard_root=g_cap,
            attempt_id="att_cap_2",
            expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114,
            expected_ticket_token="tok_cap2_1234567890",
            ledger_path=l_cap,
            expected_authority_code_sha256=auth_a,
            now_epoch=t_cap_next.timestamp(),
        )

    # --- 8b. P1-2: Timed-out in-flight generation marks llm_calls_outstanding=1 & unknown token usage ---
    release_hung = threading.Event()

    class _HungLLM:
        def generate_from_token_ids(self, **kwargs: Any) -> Any:
            release_hung.wait(timeout=2.0)
            raise RuntimeError("cancelled_after_timeout")

        def cancel_active(self) -> None:
            return None

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as pool_to:
        try:
            tr_to = run_single_live_cell(
                pool=pool_to,
                slot_index=0,
                task=tasks_3[0],
                harness=s_full_4[0],
                tokenizer=MockTestTokenizer(),
                llm=_HungLLM(),  # type: ignore[arg-type]
                experiment_prefix="exp_to_r18",
                step_timeout_s=0.08,
            )
            assert tr_to.eval_result.status == "timeout"
            assert tr_to.llm_calls_issued == 1
            assert tr_to.llm_calls_completed == 0
            assert tr_to.llm_calls_outstanding == 1
            assert tr_to.has_unknown_llm_usage is True
            assert tr_to.prompt_tokens_total is None
            assert tr_to.completion_tokens_total is None
            assert tr_to.kv_cached_tokens_total is None
        finally:
            release_hung.set()
            pool_to.drain_outstanding_callbacks(2.0)


def test_s2_r19_regressions_unified_credit_reconcile_exact_json_timestamps_stage_e_and_telemetry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exhaustive regressions for S2-R19 P0-1..P0-4 and P1-1..P1-2:
      1. P0-1: Supplied live Modal account receipt (`runs/modal_h100/modal_billing_summary_pre_path_d.json`)
         passes BOTH pre-run and post-run (+$1 compute/metered/credits + $1 closed-hour report rows) under ONE
         unified cent-quantized reconciliation rule; unresolved >$0.01 breakdown discrepancy keeps higher spend
         and yields `hold_unverifiable_post_run_billing` (not a proven permanent policy breach), while nonzero
         billed/plan and >$30 grant still yield `hold_credit_only_policy_violation`.
      2. P0-2: Duplicate financial JSON keys rejected at every nesting level (and post-run duplicate nonzero
         billed_cost still triggers `hold_credit_only_policy_violation`); durable records reject high-precision
         tampered JSON numbers `11.5000000000000000000000000001` and `9.0000000000000000000000000001`; integer
         nanosecond duration `600_004_000_000` ns prices to exact 4dp ceiling `$0.7855` (never rounded to `600.00`!).
      3. P0-3: Admission binds pre-snapshot time, cycle, and expiry across `reserve`, `check_claim_admissible`,
         and `claim` (refusing suspended cross-cycle or stale >900s snapshots); clearance preserves BOTH post-query
         bounds and refuses `03:59:59Z -> 04:00:01Z` open-hour start OR invalid `summary_started_utc`.
      4. P0-4: Full `run_stage_e_live_smoke` driver path with 18 tasks (live `[10,8,6,4]` vs ref `[9,8,6,4]`)
         persists `stage_e_live_audit_smoke.json` (`status="oracle_contradiction_failed"`) AND `stage_e_ordered_reveal_ledger.json`
         even when `run_sealed_cohort_policy` raises on `9/18 != 10/18`, with NO `path_d_summary.json`;
         `_finalize_and_validate_stage_e` independently validates nested `all_matched` & counts while keeping a
         wrong statistical winner with matching revealed cells distinct from an oracle contradiction.
      5. P1-1: Synchronized failed-cell telemetry snapshot eliminates `completed=1, tokens=0` and
         `issued=1, failed=1, outstanding=1` races under callback timeouts.
      6. P1-2: `assert_post_run_cli_success` requires affirmative `"verified_zero_billed_attributed_credit_only"` on
         BOTH local receipt and authority record; missing `caller_budget_cap_usd_exact` fails recovery closed.
    """
    import copy as _copy
    import datetime as _dt
    from decimal import Decimal as _Decimal
    import shutil as _shutil
    import tempfile as _tempfile
    import subprocess as _subproc
    import time as _time
    import scripts.h100_driver as _h100_drv
    from gateaudit.appworld_pool import IsolatedAppWorldPool, TaskDescriptor, WorldEvalResult, WorldTimingBreakdown
    from gateaudit.live_sglang import LLMResponse, run_single_live_cell
    from gateaudit.spend_guard import (
        _load_validated_ledger,
        apply_post_run_billing_compliance,
        assert_post_run_cli_success,
        bootstrap_spend_ledger,
        build_volume_admission_ticket,
        claim_volume_admission_ticket,
        compute_duration_cost_exact,
        compute_exact_duration_seconds_fraction,
        execute_spend_authority_op,
        loads_json_exact,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        query_post_run_modal_billing_summary_and_rates,
        reconcile_with_owner_terminal_evidence,
        reserve_path_d_spend_slot,
        verify_attempt_admissible_for_claim,
        write_volume_terminal_marker,
    )

    auth_a = "e" * 64
    repo_root = pathlib.Path(__file__).resolve().parent.parent

    # --- 1. P0-1: Frozen S2-R19 cent-quantized live account receipt AND live on-disk receipt fixture ---
    raw_live_sum = {
        "adjustments": {
            "credits": "-15.80000000",
            "free_storage": "-0.04679355",
            "network_egress_allowance": "-0.01216485",
            "plan_cost": "0E-8",
            "reservation_adjustment": "-0E-8",
        },
        "billed_cost": "0E-8",
        "metered_cost": "15.85895839",
        "metered_cost_breakdown": {
            "deployed_apps": "0.01548859",
            "ephemeral_apps": "15.78783619",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216485",
            "volumes": "0.04679355",
        },
    }
    live_rates = {"gpu_hour_cost_h100": "3.95", "cpu_hour_cost": "0.0473", "mem_gib_hour_cost": "0.008"}
    t_pre_live = _dt.datetime(2026, 11, 26, 5, 14, 59, tzinfo=_dt.timezone.utc)
    b_pre_live = parse_and_validate_modal_billing(
        raw_live_sum, live_rates, platform_timeout_s=6840, now_utc=t_pre_live, summary_started_utc=t_pre_live
    )
    assert b_pre_live["billed_cost_exact"] == "0"
    assert b_pre_live["remaining_free_credit_exact"] == "14.19667522"
    assert b_pre_live["queried_started_utc"] == "2026-11-26T05:14:59Z"

    # Also verify current live on-disk `runs/modal_h100/modal_billing_summary_pre_path_d.json` passes BOTH pre & post (+$1)!
    live_receipt_path = repo_root / "runs" / "modal_h100" / "modal_billing_summary_pre_path_d.json"
    if live_receipt_path.is_file():
        disk_receipt = loads_json_exact(live_receipt_path.read_text(encoding="utf-8"))
        disk_raw = disk_receipt["raw_summary"]
        b_pre_disk = parse_and_validate_modal_billing(
            disk_raw, live_rates, platform_timeout_s=6840, now_utc=t_pre_live, summary_started_utc=t_pre_live
        )
        assert b_pre_disk["billed_cost_exact"] == "0"
        disk_post_raw = _copy.deepcopy(disk_raw)
        disk_post_raw["metered_cost"] = str(_Decimal(str(disk_raw["metered_cost"])) + _Decimal("1"))
        disk_post_raw["adjustments"]["credits"] = str(_Decimal(str(disk_raw["adjustments"]["credits"])) - _Decimal("1"))
        disk_post_raw["metered_cost_breakdown"]["ephemeral_apps"] = str(
            _Decimal(str(disk_raw["metered_cost_breakdown"]["ephemeral_apps"])) + _Decimal("1")
        )
        b_post_disk, err_disk = parse_post_run_modal_billing_best_effort(
            summary_obj=disk_post_raw,
            summary_started_utc="2026-11-26T07:05:00Z",
            summary_queried_utc="2026-11-26T07:05:01Z",
            rates_obj=live_rates,
        )
        assert err_disk is None and b_post_disk is not None
        res_disk: Dict[str, Any] = {"ok": True}
        apply_post_run_billing_compliance(
            res_disk,
            billing_pre=b_pre_disk,
            billing_post=b_post_disk,
            billing_error=err_disk,
            observed_cost="0.90",
            container_min_cost_usd="0.80",
            auth_projected_max_usd="8.9536",
            app_id="ap-disk-plus1",
            run_started_utc="2026-11-26T06:05:00Z",
            run_finished_utc="2026-11-26T06:20:00Z",
            billing_report_rows=[
                {"object_id": "ap-disk-plus1", "interval_start": "2026-11-26T06:00:00", "resource": "H100", "cost": "0.80"},
                {"object_id": "ap-disk-plus1", "interval_start": "2026-11-26T06:00:00", "resource": "CPU", "cost": "0.10"},
                {"object_id": "ap-disk-plus1", "interval_start": "2026-11-26T06:00:00", "resource": "Memory", "cost": "0.10"},
            ],
        )
        assert res_disk["billing_compliance_passed"] is True
        assert res_disk["billing_compliance_status"] == "verified_zero_billed_attributed_credit_only"

    # Add exactly $1.00 to ephemeral_apps, metered_cost, and applied credits + $1.00 closed-hour rows -> MUST PASS!
    raw_post_plus1 = _copy.deepcopy(raw_live_sum)
    raw_post_plus1["metered_cost"] = "16.85895839"
    raw_post_plus1["adjustments"]["credits"] = "-16.80000000"
    raw_post_plus1["metered_cost_breakdown"]["ephemeral_apps"] = "16.78783619"
    b_post_plus1, err_plus1 = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_plus1,
        summary_started_utc="2026-11-26T07:05:00Z",
        summary_queried_utc="2026-11-26T07:05:01Z",
        rates_obj=live_rates,
    )
    assert err_plus1 is None and b_post_plus1 is not None
    res_plus1: Dict[str, Any] = {"ok": True}
    obs_plus1 = apply_post_run_billing_compliance(
        res_plus1,
        billing_pre=b_pre_live,
        billing_post=b_post_plus1,
        billing_error=err_plus1,
        observed_cost="0.90",
        container_min_cost_usd="0.80",
        auth_projected_max_usd="8.9536",
        app_id="ap-live-plus1",
        run_started_utc="2026-11-26T06:05:00Z",
        run_finished_utc="2026-11-26T06:20:00Z",
        billing_report_rows=[
            {"object_id": "ap-live-plus1", "interval_start": "2026-11-26T06:00:00", "resource": "H100", "cost": "0.80"},
            {"object_id": "ap-live-plus1", "interval_start": "2026-11-26T06:00:00", "resource": "CPU", "cost": "0.10"},
            {"object_id": "ap-live-plus1", "interval_start": "2026-11-26T06:00:00", "resource": "Memory", "cost": "0.10"},
        ],
    )
    assert res_plus1["billing_compliance_passed"] is True
    assert res_plus1["billing_compliance_status"] == "verified_zero_billed_attributed_credit_only"
    assert obs_plus1 == _Decimal("1.00")  # Like-for-like delta retains exact $1.00 new spend (baseline gap kept separate!)
    assert res_plus1["billing_pre_baseline_rounding_gap_exact"] == "0.00332479"

    # Unresolved >$0.01 breakdown discrepancy (volumes +$0.05 above free_storage, billed/plan=0, compute-credits<=$0.01):
    # pre-run refuses, post-run retains higher spend and classifies as unverifiable (NOT permanent policy breach)!
    raw_discrep = _copy.deepcopy(raw_post_plus1)
    raw_discrep["metered_cost_breakdown"]["volumes"] = "0.09679355"
    with pytest.raises(RuntimeError, match="BILLING GUARD REFUSED"):
        parse_and_validate_modal_billing(raw_discrep, live_rates, platform_timeout_s=6840, now_utc=t_pre_live)
    b_post_disc, err_disc = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_discrep,
        summary_started_utc="2026-11-26T07:05:00Z",
        summary_queried_utc="2026-11-26T07:05:01Z",
        rates_obj=live_rates,
    )
    res_disc: Dict[str, Any] = {"ok": True}
    obs_disc = apply_post_run_billing_compliance(
        res_disc,
        billing_pre=b_pre_live,
        billing_post=b_post_disc,
        billing_error=err_disc,
        observed_cost="0.90",
        container_min_cost_usd="0.80",
        auth_projected_max_usd="8.9536",
        app_id="ap-live-disc",
        run_started_utc="2026-11-26T06:05:00Z",
        run_finished_utc="2026-11-26T06:20:00Z",
        billing_report_rows=[
            {"object_id": "ap-live-disc", "interval_start": "2026-11-26T06:00:00", "resource": "H100", "cost": "0.80"},
            {"object_id": "ap-live-disc", "interval_start": "2026-11-26T06:00:00", "resource": "CPU", "cost": "0.10"},
            {"object_id": "ap-live-disc", "interval_start": "2026-11-26T06:00:00", "resource": "Memory", "cost": "0.10"},
        ],
    )
    assert res_disc["billing_compliance_passed"] is False
    assert res_disc["billing_compliance_status"] == "hold_unverifiable_post_run_billing"
    assert _Decimal(res_disc["billing_breakdown_delta_exact"]) >= _Decimal("1.05")
    assert res_disc["billing_pre_baseline_rounding_gap_exact"] == "0.00332479"
    assert obs_disc == _Decimal("8.9536")

    # --- 2. P0-2a: Duplicate JSON keys rejected pre-run AND caught adversely post-run ---
    dup_sum_json = '{"billed_cost": 0.01, ' + json.dumps(raw_live_sum)[1:]
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        loads_json_exact(dup_sum_json)

    def _fake_dup_cli(cmd: list[str], **_kwargs: Any) -> str:
        if cmd[:3] == ["modal", "billing", "summary"]:
            return dup_sum_json
        return json.dumps(live_rates)

    monkeypatch.setattr(_subproc, "check_output", _fake_dup_cli)
    b_post_dup, err_dup = query_post_run_modal_billing_summary_and_rates()
    assert err_dup is not None and "Duplicate JSON key" in err_dup
    assert b_post_dup is not None and b_post_dup["billed_cost_exact"] == "0.01"
    res_dup: Dict[str, Any] = {"ok": True}
    apply_post_run_billing_compliance(
        res_dup,
        billing_pre=b_pre_live,
        billing_post=b_post_dup,
        billing_error=err_dup,
        observed_cost="1.0",
        auth_projected_max_usd="8.9536",
    )
    assert res_dup["billing_compliance_status"] == "hold_credit_only_policy_violation"

    # --- 2b. P0-2b: Durable records reject high-precision tampered JSON numbers without float64 loss ---
    g_prec = tmp_path / "r19_durable_prec"
    l_prec = g_prec / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_prec, ledger_path=l_prec)
    # Tamper header cumulative_ceiling_usd to 11.5000000000000000000000000001
    raw_hdr_txt = l_prec.read_text(encoding="utf-8").replace("11.5", "11.5000000000000000000000000001")
    l_prec.write_text(raw_hdr_txt, encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        _load_validated_ledger(l_prec, guard_root=g_prec)

    # Tamper row projected_max_usd to 9.0000000000000000000000000001
    g_pmax = tmp_path / "r19_pmax_prec"
    l_pmax = g_pmax / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_pmax, ledger_path=l_pmax)
    reserve_path_d_spend_slot(
        ledger_path=l_pmax, guard_root=g_pmax, attempt_id="att_pmax",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.19, authority_code_sha256=auth_a,
    )
    l_pmax.write_text(
        l_pmax.read_text(encoding="utf-8").replace("8.9536", "9.0000000000000000000000000001"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT"):
        _load_validated_ledger(l_pmax, guard_root=g_pmax)

    # --- 2c. P0-2c: Exact nanosecond duration 600_004_000_000 ns -> $0.7855 (NOT $0.7854!) ---
    dur_fr = compute_exact_duration_seconds_fraction(duration_ns=600_004_000_000, duration_s=600.00)
    _, _, ceil_ns_cost = compute_duration_cost_exact(dur_fr, "4.7124")
    assert ceil_ns_cost == _Decimal("0.7855")

    g_ns = tmp_path / "r19_ns_marker"
    l_ns = g_ns / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_ns, ledger_path=l_ns)
    reserve_path_d_spend_slot(
        ledger_path=l_ns, guard_root=g_ns, attempt_id="att_ns_pf", mode="preflight",
        projected_max_usd=0.7854, remaining_free_credit_usd=14.19, authority_code_sha256=auth_a,
    )
    tk_ns = build_volume_admission_ticket(
        attempt_id="att_ns_pf", mode="preflight", max_allocation_minutes=10,
        platform_timeout_s=600, projected_max_usd=0.7854, ticket_token="tok_ns_" + "n" * 20,
        authority_code_sha256=auth_a,
    )
    (g_ns / "tickets").mkdir(parents=True, exist_ok=True)
    (g_ns / "tickets" / "att_ns_pf.json").write_text(json.dumps(tk_ns), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_ns, attempt_id="att_ns_pf", expected_mode="preflight",
        expected_max_allocation_minutes=10, expected_ticket_token=tk_ns["ticket_token"],
        ledger_path=l_ns, expected_authority_code_sha256=auth_a,
    )
    write_volume_terminal_marker(
        g_ns,
        "att_ns_pf",
        {
            "attempt_id": "att_ns_pf", "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": "2026-11-26T05:50:00Z", "terminal_utc": "2026-11-26T06:00:00Z", "ok": True, "driver_rc": 0,
            "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 600_004_000_000, "pre_commit_container_s": 600.0,
            "fatal_error": None, "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True,
            "teardown_error": None,
        },
    )
    rec_ns = reconcile_with_owner_terminal_evidence(
        guard_root=g_ns, ledger_path=l_ns, attempt_id="att_ns_pf",
        requested_status="completed_ok", observed_cost_usd="0.7854", expected_authority_code_sha256=auth_a,
    )
    assert rec_ns["reconciled_cost_usd"] == 0.7855

    # --- 3. P0-3a: Admission pre-snapshot binding (suspended launcher across cycle / stale >900s) ---
    class _MemVol:
        def reload(self) -> None:
            pass
        def commit(self) -> None:
            pass

    g_ts = tmp_path / "r19_pre_snap"
    l_ts = g_ts / "ledger.json"
    vol_ts = _MemVol()
    boot_ts = execute_spend_authority_op(vol=vol_ts, guard_root=g_ts, account_ledger=l_ts, authority_sha=auth_a, op="bootstrap")
    ts_rev_sha = boot_ts["ledger_state_sha256"]
    raw_pre_ts, raw_rates_ts = _make_raw_pre_snapshot("14.19")

    # Suspended across month-end (pre-snapshot Nov 26, resumed Dec 1) -> REFUSED at reserve!
    with pytest.raises(RuntimeError, match="cross-cycle|differs from current"):
        execute_spend_authority_op(
            vol=vol_ts, guard_root=g_ts, account_ledger=l_ts, authority_sha=auth_a, op="reserve",
            attempt_id="att_cross_cycle", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="14.19", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_cc_" + "x" * 20,
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-26T05:14:59Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=ts_rev_sha,
            billing_pre_raw_summary=raw_pre_ts, billing_pre_rates=raw_rates_ts,
            now_utc=_dt.datetime(2026, 12, 1, 0, 5, 0, tzinfo=_dt.timezone.utc),
        )
    # Stale pre-snapshot (901s old) -> REFUSED at reserve!
    with pytest.raises(RuntimeError, match="expired"):
        execute_spend_authority_op(
            vol=vol_ts, guard_root=g_ts, account_ledger=l_ts, authority_sha=auth_a, op="reserve",
            attempt_id="att_stale_snap", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="14.19", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_st_" + "x" * 20,
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-26T05:00:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=ts_rev_sha,
            billing_pre_raw_summary=raw_pre_ts, billing_pre_rates=raw_rates_ts,
            now_utc=_dt.datetime(2026, 11, 26, 5, 15, 1, tzinfo=_dt.timezone.utc),
        )
    # Valid reserve at t0 + 800s -> ticket lifetime MUST be capped at t0 + 900s (100s left, NOT fresh 900s!)
    t_res_sim = _dt.datetime(2026, 11, 26, 5, 13, 20, tzinfo=_dt.timezone.utc)
    tok_cap_life = "tok_life_" + "y" * 20
    execute_spend_authority_op(
        vol=vol_ts, guard_root=g_ts, account_ledger=l_ts, authority_sha=auth_a, op="reserve",
        attempt_id="att_cap_life", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd="14.19", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token=tok_cap_life,
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-26T05:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=ts_rev_sha,
        billing_pre_raw_summary=raw_pre_ts, billing_pre_rates=raw_rates_ts,
        now_utc=t_res_sim,
    )
    # 101s later (05:15:01Z > 05:15:00Z snapshot expiry) -> BOTH check_claim_admissible AND claim MUST REFUSE!
    t_after_exp = _dt.datetime(2026, 11, 26, 5, 15, 1, tzinfo=_dt.timezone.utc)
    with pytest.raises(RuntimeError, match="ADMISSION REFUSED.*expired"):
        execute_spend_authority_op(
            vol=vol_ts, guard_root=g_ts, account_ledger=l_ts, authority_sha=auth_a, op="check_claim_admissible",
            attempt_id="att_cap_life", mode="path_d_pilot", max_allocation_minutes=114,
            ticket_token=tok_cap_life, expected_authority_code_sha256=auth_a, now_utc=t_after_exp,
        )
    with pytest.raises(RuntimeError, match="ADMISSION REFUSED.*expired"):
        execute_spend_authority_op(
            vol=vol_ts, guard_root=g_ts, account_ledger=l_ts, authority_sha=auth_a, op="claim",
            attempt_id="att_cap_life", mode="path_d_pilot", max_allocation_minutes=114,
            ticket_token=tok_cap_life, expected_authority_code_sha256=auth_a, now_utc=t_after_exp,
        )

    # --- 3b. P0-3b: Clearance rejects 03:59:59Z -> 04:00:01Z open-hour start AND invalid summary_started_utc ---
    t_pre_03 = _dt.datetime(2026, 11, 25, 2, 55, 0, tzinfo=_dt.timezone.utc)
    b_pre_03 = parse_and_validate_modal_billing(raw_live_sum, live_rates, platform_timeout_s=6840, now_utc=t_pre_03)
    b_post_straddle_hr, err_sh = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_plus1,
        summary_started_utc="2026-11-25T03:59:59Z",
        summary_queried_utc="2026-11-25T04:00:01Z",
        rates_obj=live_rates,
    )
    assert err_sh is None and b_post_straddle_hr is not None
    assert b_post_straddle_hr["queried_started_utc"] == "2026-11-25T03:59:59Z"
    res_sh: Dict[str, Any] = {"ok": True}
    apply_post_run_billing_compliance(
        res_sh,
        billing_pre=b_pre_03,
        billing_post=b_post_straddle_hr,
        billing_error=err_sh,
        observed_cost="0.90",
        container_min_cost_usd="0.80",
        auth_projected_max_usd="8.9536",
        app_id="ap-hr-open",
        run_started_utc="2026-11-25T03:10:00Z",
        run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=[
            {"object_id": "ap-hr-open", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.80"},
            {"object_id": "ap-hr-open", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.10"},
            {"object_id": "ap-hr-open", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.10"},
        ],
    )
    assert res_sh["billing_compliance_passed"] is False
    assert res_sh["billing_compliance_status"] == "hold_unposted_or_unattributable_post_run_billing"

    b_post_badstart, err_bs = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_plus1,
        summary_started_utc="NOT-A-VALID-TIMESTAMP",
        summary_queried_utc="2026-11-25T04:05:00Z",
        rates_obj=live_rates,
    )
    assert err_bs is not None and "summary_started_utc" in err_bs
    res_bs: Dict[str, Any] = {"ok": True}
    apply_post_run_billing_compliance(
        res_bs,
        billing_pre=b_pre_03,
        billing_post=b_post_badstart,
        billing_error=err_bs,
        observed_cost="0.90",
        container_min_cost_usd="0.80",
        auth_projected_max_usd="8.9536",
        app_id="ap-bad-start",
        run_started_utc="2026-11-25T03:10:00Z",
        run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=[
            {"object_id": "ap-bad-start", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.80"},
            {"object_id": "ap-bad-start", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.10"},
            {"object_id": "ap-bad-start", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.10"},
        ],
    )
    assert res_bs["billing_compliance_passed"] is False
    assert res_bs["billing_compliance_status"] == "hold_unverifiable_post_run_billing"

    # --- 4. P0-4: Full Stage E driver path (`run_stage_e_live_smoke`) with 18 tasks [10,8,6,4] vs [9,8,6,4] ---
    #     Runner raises on 9/18 != 10/18 -> MUST STILL persist `stage_e_live_audit_smoke.json` (oracle_contradiction_failed)
    #     and `stage_e_ordered_reveal_ledger.json`, with NO `path_d_summary.json`!
    tok_e = MockTestTokenizer()
    from gateaudit.harnesses import make_default_full_harnesses, make_default_p1_harnesses
    s_full_4 = make_default_full_harnesses(max_steps=4)
    s_p1_4 = make_default_p1_harnesses(max_steps=2)
    smoke_tasks_18 = tuple(
        TaskDescriptor(
            task_id=f"f{fam:02d}_{var}",
            family_id=f"f{fam:02d}",
            variant_index=var,
            split="dev",
            instruction=f"Task f{fam:02d}_{var}",
        )
        for fam in range(6)
        for var in (1, 2, 3)
    )
    # Live totals [10, 8, 6, 4]; ref totals [9, 8, 6, 4] (task 9, cand 0 flips 1 -> 0!)
    live_targets = {0: 10, 1: 8, 2: 6, 3: 4}
    live_mat = {(i, c): (1 if i < live_targets[c] else 0) for i in range(18) for c in range(4)}
    ref_mat = dict(live_mat)
    ref_mat[(9, 0)] = 0  # 9/18 != 10/18, winner 0 unchanged!

    # Map rendered Turn-1 prompt tokens -> (task_idx, cand_idx) so scripted HTTP returns Pass/Fail deterministically!
    # Local sqlite pool returns tgc_pass=1 iff action contains "PASS_ACTION" (via mock pool below).
    class _StageEMockClient:
        def verify_flush_with_sentinel(self, _tok: Any) -> Dict[str, Any]:
            return {"ok": True, "sentinel_cached_tokens": 0}

        def scoped_client(self, **kwargs: Any) -> Any:
            return self

        def generate_from_token_ids(self, *, token_ids: Sequence[int], **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                assistant_text="```python\npass\n```",
                action_code="pass",
                prompt_tokens=len(token_ids),
                completion_tokens=2,
                kv_cached_tokens=0,
                simulated_or_wall_ms=1.0,
                completion_token_ids=(1, 2),
            )

        def generate_raw_from_token_ids(self, token_ids: Sequence[int], *args: Any, **kwargs: Any) -> Tuple[str, int, int, int, float, Tuple[int, ...]]:
            return ("ok", len(token_ids), 1, 0, 1.0, (1,))

        def cancel_active(self) -> None:
            return None

    task_id_to_idx = {t.task_id: idx for idx, t in enumerate(smoke_tasks_18)}
    harness_name_to_idx = {h.name: idx for idx, h in enumerate(s_full_4)}

    class _StageEMockPool:
        num_workers = 4

        def run_interactive_session(
            self, *, slot_index: int, task_id: str, experiment_name: str, step_callback: Any, **kwargs: Any
        ) -> WorldEvalResult:
            step_callback(1, "", True)
            ti = task_id_to_idx[task_id]
            ci = 0
            for hname, cidx in harness_name_to_idx.items():
                if hname in experiment_name:
                    ci = cidx
                    break
            tgc = live_mat[(ti, ci)]
            return WorldEvalResult(
                task_id=task_id,
                experiment_name=experiment_name,
                status="ok",
                tgc_pass=tgc,
                collateral_intact=None,
                digest=f"dig_{ti}_{ci}_{tgc}",
                digest_kind="appworld_db_state_v3",
                attempted_steps=1,
                completed_steps=1,
                recoverable_step_errors=(),
                timed_out=False,
                error=None,
                timing=WorldTimingBreakdown(1.0, 1.0, 1.0, 0.5, 0.5, 4.0),
                worker_pid=12345,
            )

    stage_e_out = tmp_path / "stage_e_full_driver_contradiction"
    stage_e_out.mkdir()
    with pytest.raises(RuntimeError, match="Stage E fixed-oracle contradiction"):
        _h100_drv.run_stage_e_live_smoke(
            smoke_tasks=smoke_tasks_18,
            ref_outcomes=ref_mat,
            cal_source="none_fixed_lazy_row_no_target_model",
            smoke_policy_arm="fixed_lazy_row",
            sel=None,
            pool=_StageEMockPool(),  # type: ignore[arg-type]
            tok=tok_e,
            client=_StageEMockClient(),  # type: ignore[arg-type]
            regime="A_same_oracle_deterministic",
            s_full_h=s_full_4,
            s_p1_h=s_p1_4,
            step_timeout_s=5.0,
            task_timeout_s=30.0,
            out_dir=stage_e_out,
            config_sha="a" * 64,
            expected_digest_kind="appworld_db_state_v3",
            b_cells=16,
        )
    smoke_receipt_p = stage_e_out / "stage_e_live_audit_smoke.json"
    reveal_ledger_p = stage_e_out / "stage_e_ordered_reveal_ledger.json"
    assert smoke_receipt_p.is_file()
    assert reveal_ledger_p.is_file()
    assert not (stage_e_out / "path_d_summary.json").exists()
    smoke_rec = json.loads(smoke_receipt_p.read_text(encoding="utf-8"))
    assert smoke_rec["status"] == "oracle_contradiction_failed"
    assert smoke_rec["same_oracle_revealed_cell_validation_passed"] is False
    assert smoke_rec["revealed_cell_reference_agreement"]["all_matched"] is False
    assert smoke_rec["revealed_cell_reference_agreement"]["mismatched_cells"] == 1

    # Finalizer MUST independently reject top-level True when nested all_matched=False!
    fin_bad_dir = tmp_path / "stage_e_fin_nested"
    fin_bad_dir.mkdir()
    with pytest.raises(RuntimeError, match="Stage E fixed-oracle contradiction"):
        _h100_drv._finalize_and_validate_stage_e(
            {
                "status": "measured",
                "same_oracle_revealed_cell_validation_passed": True,
                "revealed_cell_reference_agreement": {
                    "available": True,
                    "revealed_cells_checked": 72,
                    "revealed_cells_matched": 71,
                    "mismatched_cells": 1,
                    "all_matched": False,
                },
            },
            fin_bad_dir,
        )
    # Wrong statistical winner with ALL revealed cells matching MUST NOT be treated as an oracle contradiction!
    fin_stat_dir = tmp_path / "stage_e_fin_stat_wrong"
    fin_stat_dir.mkdir()
    _h100_drv._finalize_and_validate_stage_e(
        {
            "status": "measured",
            "exact_winner_match_vs_separate_reference": False,
            "same_oracle_revealed_cell_validation_passed": True,
            "revealed_cell_reference_agreement": {
                "available": True,
                "revealed_cells_checked": 32,
                "revealed_cells_matched": 32,
                "mismatched_cells": 0,
                "all_matched": True,
            },
        },
        fin_stat_dir,
    )
    assert (fin_stat_dir / "stage_e_live_audit_smoke.json").is_file()

    # --- 5. P1-1: Synchronized failed-cell telemetry snapshot prevents races under callback timeouts ---
    for race_mode in ("return_after_timeout", "raise_after_timeout"):
        gate_ev = threading.Event()

        class _RacyLLM:
            def __init__(self, mode_s: str, ev: threading.Event) -> None:
                self._mode = mode_s
                self._ev = ev

            def generate_from_token_ids(self, *, token_ids: Sequence[int], **kwargs: Any) -> LLMResponse:
                self._ev.wait(timeout=1.0)
                if self._mode == "raise_after_timeout":
                    raise RuntimeError("late_failure_after_timeout")
                return LLMResponse(
                    assistant_text="done",
                    action_code=None,
                    prompt_tokens=len(token_ids),
                    completion_tokens=2,
                    kv_cached_tokens=0,
                    simulated_or_wall_ms=1.0,
                    completion_token_ids=(1, 2),
                )

            def cancel_active(self) -> None:
                # Release right at timeout boundary to exercise concurrent callback/controller interleaving!
                self._ev.set()

        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.02) as pool_r:
            try:
                tr_r = run_single_live_cell(
                    pool=pool_r,
                    slot_index=0,
                    task=smoke_tasks_18[0],
                    harness=s_full_4[0],
                    tokenizer=tok_e,
                    llm=_RacyLLM(race_mode, gate_ev),  # type: ignore[arg-type]
                    experiment_prefix=f"exp_race_{race_mode}",
                    step_timeout_s=0.04,
                )
                assert tr_r.llm_calls_completed + tr_r.llm_calls_failed + tr_r.llm_calls_outstanding == tr_r.llm_calls_issued
                assert len(tr_r.completion_token_hashes) == tr_r.llm_calls_completed
                assert len(tr_r.completion_token_counts) == tr_r.llm_calls_completed
                if tr_r.llm_calls_completed == 1:
                    assert tr_r.completed_completion_tokens_total == 2
                    assert tr_r.completed_prompt_tokens_total > 0
                if tr_r.eval_result.callback_still_running:
                    assert tr_r.has_unknown_llm_usage is True
                    assert tr_r.prompt_tokens_total is None
                    assert tr_r.completion_tokens_total is None
            finally:
                gate_ev.set()
                pool_r.drain_outstanding_callbacks(2.0)

    # --- 6. P1-2: Affirmative settlement status on BOTH sides & mandatory persisted caller cap ---
    for bad_auth_bst in (None, "", "unknown_billing_status", "hold_unposted_or_unattributable_post_run_billing"):
        with pytest.raises(SystemExit, match="BILLING COMPLIANCE HOLD"):
            assert_post_run_cli_success(
                {
                    "ok": True,
                    "billing_compliance_passed": True,
                    "billing_compliance_status": "verified_zero_billed_attributed_credit_only",
                    "account_ledger_reconciliation": {
                        "status": "completed_ok",
                        "billing_status": bad_auth_bst,
                    },
                },
                mode="path_d_pilot",
                requested_status="completed_ok",
                remote_exc=None,
                local_out=tmp_path / "aff_check.json",
            )
    # Missing caller_budget_cap_usd_exact in ledger row MUST fail closed (never silently fall back to $11.50)!
    g_nocap = tmp_path / "r19_missing_cap"
    l_nocap = g_nocap / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_nocap, ledger_path=l_nocap)
    reserve_path_d_spend_slot(
        ledger_path=l_nocap, guard_root=g_nocap, attempt_id="att_nocap",
        projected_max_usd=8.9536, remaining_free_credit_usd=14.19,
        caller_budget_cap_usd=9.50, authority_code_sha256=auth_a,
    )
    tk_nc = build_volume_admission_ticket(
        attempt_id="att_nocap", mode="path_d_pilot", max_allocation_minutes=114,
        platform_timeout_s=6840, projected_max_usd=8.9536, ticket_token="tok_nc_" + "z" * 20,
        authority_code_sha256=auth_a, caller_budget_cap_usd=9.50,
    )
    (g_nocap / "tickets").mkdir(parents=True, exist_ok=True)
    (g_nocap / "tickets" / "att_nocap.json").write_text(json.dumps(tk_nc), encoding="utf-8")
    raw_nc = json.loads(l_nocap.read_text(encoding="utf-8"))
    raw_nc["attempts"]["att_nocap"].pop("caller_budget_cap_usd_exact", None)
    raw_nc["attempts"]["att_nocap"].pop("caller_budget_cap_usd", None)
    l_nocap.write_text(json.dumps(raw_nc), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT.*caller_budget_cap_usd_exact"):
        verify_attempt_admissible_for_claim(
            guard_root=g_nocap, ledger_path=l_nocap, attempt_id="att_nocap",
            expected_mode="path_d_pilot", expected_max_allocation_minutes=114,
            expected_ticket_token=tk_nc["ticket_token"], expected_authority_code_sha256=auth_a,
        )
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT.*caller_budget_cap_usd_exact"):
        claim_volume_admission_ticket(
            guard_root=g_nocap, attempt_id="att_nocap", expected_mode="path_d_pilot",
            expected_max_allocation_minutes=114, expected_ticket_token=tk_nc["ticket_token"],
            ledger_path=l_nocap, expected_authority_code_sha256=auth_a,
        )


def test_s2_r20_regressions_intervening_credit_authority_billing_dup_merge_cent_delta_precision_unwind_and_fork_tel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    S2-R20 pre-launch regressions:
      1. P0-1: Ledger-revision binding + intervening credit debit prevent a fresh (<=900s) $9.20
         snapshot from admitting an $8.9536 pilot after an intervening preflight spends $0.3142 and
         settles; ticket persists caller_budget_cap_usd_exact, remaining_free_credit_usd_exact, and
         billing_pre_ledger_state_sha256 (also Dimension 6).
      2. P0-2: Authority refuses to clear billing HOLD (initial or replay) without attempt-bound,
         cycle-bound, closed-hour `billing_evidence` verified inside the authority (and persists+commits
         any hard policy violation discovered inside `raw_summary`).
      3. P0-3: Duplicate JSON object-vs-null/scalar conflicts in either order preserve nested
         `adjustments.plan_cost` and `$30.01` `metered_cost_breakdown` hard policy violations.
      4. P0-4: Fully posted fractional-cent `+$1.004` run with cent-quantized `+$1.00` top-level
         `metered_cost` and `credits` clears cleanly while retaining exact `$1.004` (while >$0.01
         metered lag or exact breakdown lag still holds).
      5. P0-5a/b: Noncanonical `8.95360000000000000001` durable `projected_max_usd` fails recovery
         (and `_sanitize_durable_decimals_for_json` refuses precision loss); v2 owner terminal marker
         missing or null `pre_commit_container_ns` forces `unverified_stop`.
      6. Dim 2: `IsolatedAppWorldPool.__init__` unwind retains surviving worker handles and skips
         temp-dir deletion when a worker survives SIGKILL.
      7. Dim 3: `_ScopedSGLangClient` enforces synchronous turn deadline + O(1) `close_gate` with
         zero post-deadline dispatches; forked branch timeout captures `tel_lock` telemetry snapshot
         BEFORE raising and attaches `.telemetry_snapshot` to the error.
    """
    import datetime as _dt
    from decimal import Decimal as _Decimal
    import shutil as _shutil
    import tempfile as _tempfile
    from gateaudit.appworld_pool import (
        _PROCESS_CB_LOCK,
        _PROCESS_UNTERMINATED_WORKERS,
        _WorkerSlot,
        get_unterminated_worker_slots,
    )
    from gateaudit.spend_guard import (
        ReconcileRejectedAfterAdversePersistError,
        _sanitize_durable_decimals_for_json,
        execute_spend_authority_op,
        loads_json_exact_adverse_merge,
    )

    auth_a = "2" * 64

    class _SnapVol:
        def __init__(self, mnt: pathlib.Path, bak: pathlib.Path) -> None:
            self.mnt = mnt
            self.bak = bak
            self.mnt.mkdir(parents=True, exist_ok=True)
            self.bak.mkdir(parents=True, exist_ok=True)
            self.commits = 0

        def reload(self) -> None:
            if self.mnt.exists():
                _shutil.rmtree(self.mnt)
            _shutil.copytree(self.bak, self.mnt)

        def commit(self) -> None:
            self.commits += 1
            if self.bak.exists():
                _shutil.rmtree(self.bak)
            _shutil.copytree(self.mnt, self.bak)

    # --- 1. P0-1 & Dim 6: Intervening preflight ($0.3142 actual / $0.7854 reserved) invalidates 6-min-old $9.20 snapshot ---
    vol1 = _SnapVol(tmp_path / "p01_mnt", tmp_path / "p01_bak")
    gr1 = vol1.mnt / "spend_guard"
    lp1 = gr1 / "account_spend_ledger.json"
    boot1 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="bootstrap")
    rev0 = boot1["ledger_state_sha256"]

    # Preflight runs 12:56..12:58 and verifies at 13:00:05Z (within cumulative $11.50 cap, remaining credits drop $9.20 -> $8.8858)
    t_pf_res = _dt.datetime(2026, 11, 25, 12, 56, 0, tzinfo=_dt.timezone.utc)
    raw_pre_920, raw_rates_920 = _make_raw_pre_snapshot("9.20")
    raw_pre_950, raw_rates_950 = _make_raw_pre_snapshot("9.50")
    execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
        attempt_id="pf_inter", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="9.20", caller_budget_cap_usd=10.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pf_inter_1234567890",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T12:55:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev0,
        billing_pre_raw_summary=raw_pre_920, billing_pre_rates=raw_rates_920,
        now_utc=t_pf_res,
    )
    # Dimension 6: Verify admission ticket persists caller_budget_cap_usd_exact, remaining_free_credit_usd_exact, & revision!
    tk_pf_disk = json.loads((gr1 / "tickets" / "pf_inter.json").read_text(encoding="utf-8"))
    assert tk_pf_disk["caller_budget_cap_usd_exact"] == "10.5"
    assert tk_pf_disk["remaining_free_credit_usd_exact"] == "9.2"
    assert tk_pf_disk["billing_pre_ledger_state_sha256"] == rev0

    execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="claim",
        attempt_id="pf_inter", mode="preflight", max_allocation_minutes=10,
        ticket_token="tok_pf_inter_1234567890", expected_authority_code_sha256=auth_a,
        modal_app_id="ap-pf_inter",
        now_utc=t_pf_res,
    )
    write_volume_terminal_marker(gr1, "pf_inter", {
        "attempt_id": "pf_inter", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T12:56:00Z", "terminal_utc": "2026-11-25T12:59:59Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 240_000_000_000, "pre_commit_container_s": 240.0, "fatal_error": None,
        "modal_app_id": "ap-pf_inter",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    vol1.commit()
    t_pf_settle = _dt.datetime(2026, 11, 25, 13, 0, 10, tzinfo=_dt.timezone.utc)
    ev_pf_inter = _make_verified_billing_evidence(lp1, "pf_inter", cost_str="0.3142", guard_root=gr1)
    execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_inter", requested_status="completed_ok", observed_cost_usd="0.3142",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_pf_inter, now_utc=t_pf_settle,
    )
    st1 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    rev1 = st1["ledger_state_sha256"]
    assert rev1 != rev0

    t_pilot_try = _dt.datetime(2026, 11, 25, 13, 1, 0, tzinfo=_dt.timezone.utc)
    # (1a) Passing the 12:55 snapshot bound to old revision rev0 -> REFUSED (ledger revision changed)!
    with pytest.raises(RuntimeError, match="ledger revision changed|re-query live billing"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
            attempt_id="pd_stale_rev", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="9.20", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pd_sr_1234567890",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T12:55:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev0,
            billing_pre_raw_summary=raw_pre_920, billing_pre_rates=raw_rates_920,
            now_utc=t_pilot_try,
        )
    # (1b) Even with updated revision rev1, the 6-min-old 12:55 $9.20 snapshot MUST debit intervening pf_inter ($0.7854) -> REFUSED!
    with pytest.raises(RuntimeError, match="effective remaining free credit|intervening"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
            attempt_id="pd_stale_snap_cred", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="9.20", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pd_sc_1234567890",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T12:55:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev1,
            billing_pre_raw_summary=raw_pre_920, billing_pre_rates=raw_rates_920,
            now_utc=t_pilot_try,
        )
    # (1c) Fresh 13:00:30Z snapshot with sufficient real headroom ($9.50) AFTER pf_inter verified at 13:00:10Z -> ADMITTED!
    res_fresh = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
        attempt_id="pd_fresh_ok", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd="9.50", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pd_ok_1234567890",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T13:00:30Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev1,
        billing_pre_raw_summary=raw_pre_950, billing_pre_rates=raw_rates_950,
        now_utc=t_pilot_try,
    )
    assert res_fresh["reservation"]["billing_pre_ledger_state_sha256"] == rev1

    # --- 2. P0-2: Authority refuses HOLD clearance without verified attempt/cycle-bound billing_evidence ---
    vol2 = _SnapVol(tmp_path / "p02_mnt", tmp_path / "p02_bak")
    gr2 = vol2.mnt / "spend_guard"
    lp2 = gr2 / "account_spend_ledger.json"
    rev2_0 = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
    t2_0 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
    raw_pre_1418, raw_rates_1418 = _make_raw_pre_snapshot("14.18")
    execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reserve",
        attempt_id="att_hold_clr", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="14.18", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_hc_123456789012",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T02:59:30Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev2_0,
        billing_pre_raw_summary=raw_pre_1418, billing_pre_rates=raw_rates_1418,
        now_utc=t2_0,
    )
    execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="claim",
        attempt_id="att_hold_clr", mode="preflight", max_allocation_minutes=10,
        ticket_token="tok_hc_123456789012", expected_authority_code_sha256=auth_a,
        modal_app_id="ap-att_hold_clr", now_utc=t2_0,
    )
    write_volume_terminal_marker(gr2, "att_hold_clr", {
        "attempt_id": "att_hold_clr", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 300_000_000_000, "pre_commit_container_s": 300.0, "fatal_error": None,
        "modal_app_id": "ap-att_hold_clr",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    vol2.commit()
    execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
        attempt_id="att_hold_clr", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="hold_unposted_or_unattributable_post_run_billing",
        now_utc=_dt.datetime(2026, 11, 25, 3, 6, 0, tzinfo=_dt.timezone.utc),
    )
    # (2a) Status string alone without billing_evidence MUST BE REFUSED!
    with pytest.raises(RuntimeError, match="without authority-verified"):
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
            attempt_id="att_hold_clr", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
        )
    st_still_hold = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="status")
    assert st_still_hold["ledger"]["attempts"]["att_hold_clr"]["billing_status"] == "hold_unposted_or_unattributable_post_run_billing"

    # (2b) Open-hour post-query billing_evidence (03:59:59Z < 04:00:00Z) MUST BE REFUSED!
    ev_open = _make_verified_billing_evidence(lp2, "att_hold_clr", cost_str="0.7854", guard_root=gr2)
    ev_open["billing_post"]["queried_started_utc"] = "2026-11-25T03:59:59Z"
    ev_open["billing_post"]["queried_utc"] = "2026-11-25T04:00:01Z"
    with pytest.raises(RuntimeError, match="without authority-verified"):
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
            attempt_id="att_hold_clr", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_open,
        )

    # (2c) Forged top-level zero plan_cost masking raw_summary plan_cost="0.01" MUST persist permanent hard policy HOLD + commit!
    ev_forged = _make_verified_billing_evidence(lp2, "att_hold_clr", cost_str="0.7854", guard_root=gr2)
    ev_forged["billing_post"]["raw_summary"]["adjustments"]["plan_cost"] = "0.01"
    commits_pre_forged = vol2.commits
    with pytest.raises(ReconcileRejectedAfterAdversePersistError):
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
            attempt_id="att_hold_clr", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_forged,
        )
    assert vol2.commits == commits_pre_forged + 1
    st_hard = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="status")
    assert st_hard["ledger"]["attempts"]["att_hold_clr"]["billing_status"] == "hold_credit_only_policy_violation"

    # --- 3. P0-3: Duplicate JSON object vs null/scalar in EITHER order preserves hard policy violations ---
    dup_plan_1 = (
        '{"metered_cost":"15.80","billed_cost":"0",'
        '"adjustments":{"credits":"-15.80","plan_cost":"0.01","free_storage":"0","network_egress_allowance":"0"},'
        '"adjustments":null,'
        '"metered_cost_breakdown":{"ephemeral_apps":"15.80","deployed_apps":"0"}}'
    )
    dup_plan_2 = (
        '{"metered_cost":"15.80","billed_cost":"0",'
        '"adjustments":null,'
        '"adjustments":{"credits":"-15.80","plan_cost":"0.01","free_storage":"0","network_egress_allowance":"0"},'
        '"metered_cost_breakdown":{"ephemeral_apps":"15.80","deployed_apps":"0"}}'
    )
    dup_bkd_over = (
        '{"metered_cost":"15.80","billed_cost":"0",'
        '"adjustments":{"credits":"-15.80","plan_cost":"0","free_storage":"0","network_egress_allowance":"0"},'
        '"metered_cost_breakdown":{"ephemeral_apps":"30.01","deployed_apps":"0"},'
        '"metered_cost_breakdown":null}'
    )
    live_rates = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.04730", "mem_gib_hour_cost": "0.00800"}
    base_pre_sum = {
        "metered_cost": "15.87895839", "billed_cost": "0.00000000",
        "adjustments": {"credits": "-15.82000000", "free_storage": "-0.04679355", "network_egress_allowance": "-0.01216485", "plan_cost": "0.00000000"},
        "metered_cost_breakdown": {
            "ephemeral_apps": "15.80150888", "deployed_apps": "0.01601085",
            "volumes": "0.04679355", "network_egress": "0.01216485", "llm_tokens": "0E-8",
        },
    }
    b_pre_20 = parse_and_validate_modal_billing(
        base_pre_sum, live_rates, platform_timeout_s=6840,
        now_utc=_dt.datetime(2026, 11, 25, 2, 55, 0, tzinfo=_dt.timezone.utc),
    )
    for raw_dup in (dup_plan_1, dup_plan_2, dup_bkd_over):
        merged_dup = loads_json_exact_adverse_merge(raw_dup)
        assert isinstance(merged_dup["adjustments"], dict) and isinstance(merged_dup["metered_cost_breakdown"], dict)
        bp_dup, _ = parse_post_run_modal_billing_best_effort(
            summary_obj=merged_dup,
            summary_started_utc="2026-11-25T04:00:05Z",
            summary_queried_utc="2026-11-25T04:00:07Z",
            rates_obj=live_rates,
        )
        res_dup: Dict[str, Any] = {}
        obs_dup = apply_post_run_billing_compliance(
            res_dup, billing_pre=b_pre_20, billing_post=bp_dup, billing_error="duplicate JSON key detected",
            observed_cost="1.00", auth_projected_max_usd="8.9536",
            app_id="ap-dup", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:50:00Z",
            billing_report_rows=[],
        )
        assert res_dup["billing_compliance_status"] == "hold_credit_only_policy_violation"
        if "30.01" in raw_dup:
            assert obs_dup >= _Decimal("14.19")

    # --- 4. P0-4: Cent-quantized +$1.00 top-level metered/credits with exact +$1.004 breakdown & rows clears at $1.004 ---
    sum_post_1004 = {
        "metered_cost": "16.87895839",  # +$1.00 cent-quantized
        "billed_cost": "0.00000000",
        "adjustments": {
            "credits": "-16.82000000",  # +$1.00 cent-quantized
            "free_storage": "-0.04679355",
            "network_egress_allowance": "-0.01216485",
            "plan_cost": "0.00000000",
        },
        "metered_cost_breakdown": {
            "ephemeral_apps": "16.80550888",  # +$1.00400000 exact!
            "deployed_apps": "0.01601085",
            "volumes": "0.04679355",
            "network_egress": "0.01216485",
            "llm_tokens": "0E-8",
        },
    }
    bp_1004, err_1004 = parse_post_run_modal_billing_best_effort(
        summary_obj=sum_post_1004,
        summary_started_utc="2026-11-25T04:00:05Z",
        summary_queried_utc="2026-11-25T04:00:07Z",
        rates_obj=live_rates,
    )
    assert err_1004 is None and bp_1004 is not None
    rows_1004 = [
        {"object_id": "ap-1004", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.904"},
        {"object_id": "ap-1004", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.05"},
        {"object_id": "ap-1004", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.05"},
    ]
    res_1004: Dict[str, Any] = {}
    obs_1004 = apply_post_run_billing_compliance(
        res_1004, billing_pre=b_pre_20, billing_post=bp_1004, billing_error=None,
        observed_cost="1.00", auth_projected_max_usd="8.9536",
        app_id="ap-1004", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=rows_1004, container_min_cost_usd="0.90",
    )
    assert res_1004["billing_compliance_passed"] is True
    assert res_1004["billing_compliance_status"] == "verified_zero_billed_attributed_credit_only"
    assert obs_1004 == _Decimal("1.004")  # Retains exact higher cost, NEVER $1.00!

    # Lag > $0.01 on top-level metered_delta ($0.99 vs $1.004) MUST STILL HOLD!
    sum_post_099 = json.loads(json.dumps(sum_post_1004))
    sum_post_099["metered_cost"] = "16.86895839"
    bp_099, _ = parse_post_run_modal_billing_best_effort(
        summary_obj=sum_post_099,
        summary_started_utc="2026-11-25T04:00:05Z",
        summary_queried_utc="2026-11-25T04:00:07Z",
        rates_obj=live_rates,
    )
    res_099: Dict[str, Any] = {}
    apply_post_run_billing_compliance(
        res_099, billing_pre=b_pre_20, billing_post=bp_099, billing_error=None,
        observed_cost="1.00", auth_projected_max_usd="8.9536",
        app_id="ap-1004", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:50:00Z",
        billing_report_rows=rows_1004, container_min_cost_usd="0.90",
    )
    assert res_099["billing_compliance_passed"] is False

    # --- 5. P0-5a & P0-5b: Noncanonical durable precision rejected + mandatory integer pre_commit_container_ns ---
    with pytest.raises(ValueError, match="precision loss"):
        _sanitize_durable_decimals_for_json(_Decimal("8.95360000000000000001"))

    g_p5 = tmp_path / "p05_prec"
    l_p5 = g_p5 / "ledger.json"
    bootstrap_spend_ledger(guard_root=g_p5, ledger_path=l_p5)
    reserve_path_d_spend_slot(
        ledger_path=l_p5, guard_root=g_p5, attempt_id="att_p5", mode="preflight",
        projected_max_usd=0.7854, remaining_free_credit_usd=14.18, authority_code_sha256=auth_a,
    )
    # Tamper projected_max_usd to noncanonical 20dp precision -> LEDGER CORRUPT!
    tampered_txt = l_p5.read_text(encoding="utf-8").replace("0.7854", "0.78540000000000000001", 1)
    l_p5_bad = g_p5 / "ledger_bad.json"
    l_p5_bad.write_text(tampered_txt, encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT.*noncanonical precision"):
        reserve_path_d_spend_slot(
            ledger_path=l_p5_bad, guard_root=None, attempt_id="att_p5_next", mode="preflight",
            projected_max_usd=0.7854, remaining_free_credit_usd=14.18, authority_code_sha256=auth_a,
        )
    # Missing or None pre_commit_container_ns on v2 terminal marker MUST force unverified_stop!
    tk_p5 = build_volume_admission_ticket(
        attempt_id="att_p5", mode="preflight", max_allocation_minutes=10,
        platform_timeout_s=600, projected_max_usd=0.7854, ticket_token="tok_p5_" + "p" * 20,
        authority_code_sha256=auth_a,
    )
    (g_p5 / "tickets").mkdir(parents=True, exist_ok=True)
    (g_p5 / "tickets" / "att_p5.json").write_text(json.dumps(tk_p5), encoding="utf-8")
    claim_volume_admission_ticket(
        guard_root=g_p5, attempt_id="att_p5", expected_mode="preflight",
        expected_max_allocation_minutes=10, expected_ticket_token=tk_p5["ticket_token"],
        ledger_path=l_p5, expected_authority_code_sha256=auth_a,
    )
    for bad_ns_marker in (
        {"pre_commit_container_s": 600.0},  # missing pre_commit_container_ns
        {"pre_commit_container_ns": None, "pre_commit_container_s": 600.0},  # null pre_commit_container_ns
    ):
        write_volume_terminal_marker(g_p5, "att_p5", {
            "attempt_id": "att_p5", "mode": "preflight", "owner_claimed": True,
            "terminal_utc": "2026-11-25T10:10:00Z", "ok": True, "driver_rc": 0,
            "driver_timed_out": False, "final_summary_present": True,
            "fatal_error": None, "driver_pg_verified_dead": True,
            "sglang_pg_verified_dead": True, "teardown_error": None,
            **bad_ns_marker,
        })
        r_no_ns = reconcile_with_owner_terminal_evidence(
            guard_root=g_p5, ledger_path=l_p5, attempt_id="att_p5",
            requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
        )
        assert r_no_ns["status"] == "unverified_stop"

    # --- 6. Dim 2: Constructor unwind retains surviving worker handle & preserves tmp_dir when SIGKILL fails ---
    class _UnkillableProc:
        pid = 999991
        alive = True

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    fake_proc = _UnkillableProc()

    def _fake_spawn(self_slot: Any) -> None:
        if self_slot.slot_id == 0:
            self_slot.proc = fake_proc
            self_slot.pid = fake_proc.pid
            self_slot.startup_ms = 1.0
            return
        raise RuntimeError("simulated slot 1 boot crash")

    monkeypatch.setattr(_WorkerSlot, "spawn", _fake_spawn)
    created_tmp: List[pathlib.Path] = []
    orig_mkdtemp = _tempfile.TemporaryDirectory

    class _TrackedTmpDir(orig_mkdtemp):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created_tmp.append(pathlib.Path(self.name))

    monkeypatch.setattr("gateaudit.appworld_pool.tempfile.TemporaryDirectory", _TrackedTmpDir)
    try:
        with pytest.raises(RuntimeError, match="survived SIGKILL during unwind") as exc_info:
            IsolatedAppWorldPool(num_workers=2, backend="local_sqlite")
        assert getattr(exc_info.value, "unterminated_worker_slots", ()) == (0,)
        surv_global = get_unterminated_worker_slots()
        assert any(s.proc is fake_proc for s in surv_global)
        assert created_tmp and created_tmp[0].exists()
    finally:
        fake_proc.alive = False
        with _PROCESS_CB_LOCK:
            _PROCESS_UNTERMINATED_WORKERS[:] = [
                s for s in _PROCESS_UNTERMINATED_WORKERS if s.proc is not fake_proc
            ]
        if created_tmp and created_tmp[0].exists():
            _shutil.rmtree(created_tmp[0], ignore_errors=True)
    monkeypatch.undo()

    # --- 7. Dim 3: Synchronous deadline + O(1) close_gate on _ScopedSGLangClient AND fork timeout tel_lock snapshot ---
    tok20 = MockTestTokenizer()
    cli20 = SGLangHTTPClient("http://127.0.0.1:9", tokenizer=tok20, record_request_intervals=True)
    scoped20 = cli20.scoped_client(arm_tag="dim3", task_id="t0", branch_name="b0")
    cb20 = scoped20.make_timeout_callback()
    assert callable(getattr(cb20, "close_gate", None))
    assert callable(getattr(cb20, "arm_turn_deadline", None))
    clock_box = [100.0]
    cb20.arm_turn_deadline(105.0, lambda: clock_box[0], 105.0)
    clock_box[0] = 105.0  # Cross exact deadline synchronously BEFORE cancel_active() is ever called!
    with pytest.raises(RuntimeError, match="turn deadline expired"):
        scoped20.generate_raw_from_token_ids((1, 2, 3), max_generation_tokens=4, temperature=0.0, top_p=1.0, decode_seed=42)
    assert cli20._dispatched_calls == 0

    # Also test O(1) close_gate blocks dispatch on a fresh scoped client before deadline:
    scoped20b = cli20.scoped_client(arm_tag="dim3b", task_id="t0", branch_name="b1")
    cb20b = scoped20b.make_timeout_callback()
    cb20b.arm_turn_deadline(200.0, lambda: 100.0, 200.0)
    cb20b.close_gate()
    with pytest.raises(RuntimeError, match="cancelled before"):
        scoped20b.generate_raw_from_token_ids((1, 2, 3), max_generation_tokens=4, temperature=0.0, top_p=1.0, decode_seed=42)
    assert cli20._dispatched_calls == 0

    # Fork timeout MUST capture tel_lock snapshot BEFORE raising and attach `.telemetry_snapshot`!
    import time as _time_ft

    def _slow_fork_policy(in_ids: Tuple[int, ...], _sp: Dict[str, Any]) -> Tuple[str, int]:
        _time_ft.sleep(0.35)
        return "<think>slow</think>\nTASK_COMPLETE", 0

    with _LocalMockSGLangServer(_slow_fork_policy) as srv_ft:
        cli_ft = SGLangHTTPClient(srv_ft.base_url, tokenizer=tok20, request_timeout_s=5.0)
        tasks_ft = make_synthetic_appworld_split("dev")[:1]
        harnesses_ft = make_v2_full_harnesses(max_steps=3, max_generation_tokens=64)[:2]
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool_ft:
            with pytest.raises(RuntimeError, match="telemetry: issued=") as ft_exc:
                run_parallel_forked_cohort(
                    pool=pool_ft,
                    tasks=tasks_ft,
                    harnesses=harnesses_ft,
                    tokenizer=tok20,
                    llm=cli_ft,
                    step_timeout_s=0.08,
                    task_timeout_s=0.15,
                )
            snap_ft = getattr(ft_exc.value, "telemetry_snapshot", None)
            assert isinstance(snap_ft, dict)
            assert snap_ft["timed_out"] is True
            assert snap_ft["llm_calls_issued"] >= 1
            assert snap_ft["llm_calls_issued"] == (
                snap_ft["llm_calls_completed"] + snap_ft["llm_calls_failed"] + snap_ft["llm_calls_outstanding"]
            )
            assert snap_ft["has_unknown_llm_usage"] is True
            assert snap_ft["prompt_tokens_total"] is None


def test_s2_r21_regressions_unoffset_grant_app_binding_raw_schemas_adverse_replay_gc_and_exc_telemetry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exact regressions for ALL S2-R21 blind-audit findings:
      1. P0-1: Unoffset non-compute metered spend (e.g. $0.009 storage with free_storage=0) consumes
         configured credit grant headroom BOTH pre-run ($21.04 compute + $0.009 storage -> $8.951 rem
         < $8.9536 refused!) AND post-run ($30.009 metered, $30 compute/credits -> hold_credit_only_policy_violation!).
      2. P0-2: Unconditional `billing_evidence.attempt_id` check AND mandatory durable owner-marker or
         claim-bound `modal_app_id` for billing clearance (unavailable -> compute outcome preserved,
         billing stays on HOLD on BOTH first settlement and replay!).
      3. P0-3: Committed validated raw pre-snapshot at reserve + complete independent raw pre/post
         schema parsing at settlement (missing raw post `credits`/`plan_cost` holds; raw pre
         `billed_cost="1"` with derived zero triggers permanent `hold_credit_only_policy_violation`;
         mutating raw pre away from committed hash holds!).
      4. P0-4: Rejected finalized replay with invalid caller disposition (`pending_run` AND
         `not_applicable_zero_dispatch`) at unchanged cost merges independently discovered hard
         billing violation FIRST, persists HOLD + `billing_authority_verified=False`, commits Volume
         via `ReconcileRejectedAfterAdversePersistError`, and blocks subsequent admissions!
      5. Dim 2: Surviving worker retains its `TemporaryDirectory` owner across exception cleanup +
         `gc.collect()` while alive, and cleans up orphaned directory once death is confirmed!
      6. Dim 3: Raised post-issuance transport/wire exceptions exiting `pool.run_interactive_session`
         capture synchronized `tel_lock` snapshots in BOTH `run_single_live_cell` AND
         `run_parallel_forked_cohort`, attaching `.telemetry_snapshot` with `has_unknown_llm_usage=True`
         and `prompt_tokens_total=None` rather than losing diagnostic accounting!
    """
    import datetime as _dt
    import gc as _gc
    import shutil as _shutil
    import tempfile as _tempfile
    from decimal import Decimal as _Dec
    from gateaudit.appworld_pool import (
        _PROCESS_CB_LOCK,
        _PROCESS_UNTERMINATED_WORKERS,
        _WorkerSlot,
        get_unterminated_worker_slots,
    )
    from gateaudit.spend_guard import (
        ReconcileRejectedAfterAdversePersistError,
        execute_spend_authority_op,
    )
    from gateaudit.live_sglang import run_single_live_cell

    auth_a = "c" * 64
    live_rates = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.04730", "mem_gib_hour_cost": "0.00800"}

    class _SnapVol21:
        def __init__(self, mnt_dir: pathlib.Path, bak_dir: pathlib.Path) -> None:
            self.mnt = mnt_dir
            self.bak = bak_dir
            self.commits = 0
            self.mnt.mkdir(parents=True, exist_ok=True)
            self.bak.mkdir(parents=True, exist_ok=True)

        def reload(self) -> None:
            if self.mnt.exists():
                _shutil.rmtree(self.mnt)
            _shutil.copytree(self.bak, self.mnt)

        def commit(self) -> None:
            if self.bak.exists():
                _shutil.rmtree(self.bak)
            _shutil.copytree(self.mnt, self.bak)
            self.commits += 1

    # --- 1. P0-1: Unoffset non-compute metered spend counts against configured $30 credit grant (pre & post!) ---
    t_p1 = _dt.datetime(2026, 11, 25, 10, 0, 0, tzinfo=_dt.timezone.utc)
    raw_pre_unoffset = {
        "metered_cost": "21.04900000",
        "billed_cost": "0.00000000",
        "adjustments": {
            "credits": "-21.04000000",
            "free_storage": "0.00000000",
            "network_egress_allowance": "0.00000000",
            "plan_cost": "0.00000000",
        },
        "metered_cost_breakdown": {
            "ephemeral_apps": "21.04000000",
            "deployed_apps": "0.00000000",
            "volumes": "0.00900000",
        },
    }
    parsed_pre_unoff = parse_and_validate_modal_billing(
        raw_pre_unoffset, live_rates, platform_timeout_s=6840, now_utc=t_p1, enforce_free_credit_policy=True
    )
    assert parsed_pre_unoff["remaining_free_credit_exact"] == "8.951"
    assert _Dec(parsed_pre_unoff["remaining_free_credit_exact"]) < _Dec("8.9536")

    vol_p1 = _SnapVol21(tmp_path / "p1_mnt", tmp_path / "p1_bak")
    gr_p1 = vol_p1.mnt / "spend_guard"
    lp_p1 = gr_p1 / "account_spend_ledger.json"
    rev_p1 = execute_spend_authority_op(vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
    # Even if caller tries to pass inflated remaining_free_credit_usd="8.96", authority parses raw_pre_unoffset -> REFUSED!
    with pytest.raises(RuntimeError, match="remaining_free_credit|exceeds"):
        execute_spend_authority_op(
            vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth_a, op="reserve",
            attempt_id="att_unoff_pre", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="8.96", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_unoff_1234567890",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T09:59:30Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev_p1,
            billing_pre_raw_summary=raw_pre_unoffset, billing_pre_rates=live_rates,
            now_utc=t_p1,
        )
    # Post-run closed-hour with $30.009 metered, $30 compute/credits, $0.009 unoffset storage -> policy HOLD!
    raw_post_over_grant = {
        "metered_cost": "30.00900000",
        "billed_cost": "0.00000000",
        "adjustments": {
            "credits": "-30.00000000",
            "free_storage": "0.00000000",
            "network_egress_allowance": "0.00000000",
            "plan_cost": "0.00000000",
        },
        "metered_cost_breakdown": {
            "ephemeral_apps": "30.00000000",
            "deployed_apps": "0.00000000",
            "volumes": "0.00900000",
        },
    }
    b_post_og, err_og = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_over_grant,
        summary_started_utc="2026-11-25T11:00:05Z",
        summary_queried_utc="2026-11-25T11:00:07Z",
        rates_obj=live_rates,
    )
    assert err_og is None and b_post_og is not None
    og_res: Dict[str, Any] = {}
    apply_post_run_billing_compliance(
        og_res,
        billing_pre=parsed_pre_unoff,
        billing_post=b_post_og,
        billing_error=None,
        observed_cost="8.9536",
        auth_projected_max_usd="8.9536",
        app_id="ap-og-21",
        run_started_utc="2026-11-25T10:01:00Z",
        run_finished_utc="2026-11-25T10:55:00Z",
        billing_report_rows=[
            {"object_id": "ap-og-21", "interval_start": "2026-11-25T10:00:00", "resource": "H100", "cost": "8.9336"},
            {"object_id": "ap-og-21", "interval_start": "2026-11-25T10:00:00", "resource": "CPU", "cost": "0.01"},
            {"object_id": "ap-og-21", "interval_start": "2026-11-25T10:00:00", "resource": "Memory", "cost": "0.01"},
        ],
        billing_report_error=None,
        container_min_cost_usd="0.01",
        cumulative_committed_before_usd="0",
        cumulative_budget_ceiling_usd="11.50",
    )
    assert og_res["billing_compliance_passed"] is False
    assert og_res["billing_compliance_status"] == "hold_credit_only_policy_violation"
    assert og_res["billing_post_run_configured_grant_exceeded"] is True
    assert og_res["billing_post_run_grant_usage_exact"] == "30.009"

    # --- 2. P0-2: Mandatory attempt_id AND durable owner/claim modal_app_id (initial & replay!) ---
    vol_p2 = _SnapVol21(tmp_path / "p2_mnt", tmp_path / "p2_bak")
    gr_p2 = vol_p2.mnt / "spend_guard"
    lp_p2 = gr_p2 / "account_spend_ledger.json"
    rev_p2 = execute_spend_authority_op(vol=vol_p2, guard_root=gr_p2, account_ledger=lp_p2, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
    raw_pre_14, raw_rates_14 = _make_raw_pre_snapshot("14.20")
    t_p2 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
    execute_spend_authority_op(
        vol=vol_p2, guard_root=gr_p2, account_ledger=lp_p2, authority_sha=auth_a, op="reserve",
        attempt_id="att_no_app", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="14.20", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_noapp_1234567890",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T02:59:30Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev_p2,
        billing_pre_raw_summary=raw_pre_14, billing_pre_rates=raw_rates_14,
        now_utc=t_p2,
    )
    # Claim WITHOUT modal_app_id and terminal marker with modal_app_id=None -> billing clearance MUST FAIL on first & replay!
    execute_spend_authority_op(
        vol=vol_p2, guard_root=gr_p2, account_ledger=lp_p2, authority_sha=auth_a, op="claim",
        attempt_id="att_no_app", mode="preflight", max_allocation_minutes=10,
        ticket_token="tok_noapp_1234567890", expected_authority_code_sha256=auth_a, now_utc=t_p2,
    )
    write_volume_terminal_marker(gr_p2, "att_no_app", {
        "attempt_id": "att_no_app", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 300_000_000_000, "pre_commit_container_s": 300.0, "fatal_error": None,
        "modal_app_id": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    vol_p2.commit()
    ev_unrel = _make_verified_billing_evidence(lp_p2, "att_no_app", cost_str="0.7854", app_id="ap-unrelated", guard_root=gr_p2)
    ev_unrel.pop("attempt_id", None)
    # First settlement requesting clearance without durable modal_app_id MUST preserve completed_ok,
    # persist billing on HOLD (`hold_unverifiable_post_run_billing`), commit Volume, and refuse clearance!
    commits_pre_p2 = vol_p2.commits
    with pytest.raises(ReconcileRejectedAfterAdversePersistError, match="without authority-verified"):
        execute_spend_authority_op(
            vol=vol_p2, guard_root=gr_p2, account_ledger=lp_p2, authority_sha=auth_a, op="reconcile",
            attempt_id="att_no_app", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_unrel, now_utc=_dt.datetime(2026, 11, 25, 4, 1, 0, tzinfo=_dt.timezone.utc),
        )
    assert vol_p2.commits == commits_pre_p2 + 1
    st_p2_after = execute_spend_authority_op(vol=vol_p2, guard_root=gr_p2, account_ledger=lp_p2, authority_sha=auth_a, op="status")
    row_no_app = st_p2_after["ledger"]["attempts"]["att_no_app"]
    assert row_no_app["status"] == "completed_ok"
    assert row_no_app["billing_status"] == "hold_unverifiable_post_run_billing"
    assert row_no_app["billing_authority_verified"] is False
    # Replay with unrelated app_id (even with attempt_id restored) STILL refused because no durable app_id exists!
    ev_unrel["attempt_id"] = "att_no_app"
    with pytest.raises(RuntimeError, match="lacks a durable owner-marker or claim-bound modal_app_id"):
        execute_spend_authority_op(
            vol=vol_p2, guard_root=gr_p2, account_ledger=lp_p2, authority_sha=auth_a, op="reconcile",
            attempt_id="att_no_app", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_unrel, now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
        )
    st_p2_replay = execute_spend_authority_op(vol=vol_p2, guard_root=gr_p2, account_ledger=lp_p2, authority_sha=auth_a, op="status")
    assert st_p2_replay["ledger"]["attempts"]["att_no_app"]["status"] == "completed_ok"
    assert st_p2_replay["ledger"]["attempts"]["att_no_app"]["billing_status"] == "hold_unverifiable_post_run_billing"

    # --- 3. P0-3: Complete raw pre/post schema validation & committed pre-snapshot hash ---
    vol_p3 = _SnapVol21(tmp_path / "p3_mnt", tmp_path / "p3_bak")
    gr_p3 = vol_p3.mnt / "spend_guard"
    lp_p3 = gr_p3 / "account_spend_ledger.json"
    rev_p3 = execute_spend_authority_op(vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
    # Reserve without raw pre-snapshot MUST fail!
    with pytest.raises(RuntimeError, match="billing_pre_raw_summary"):
        execute_spend_authority_op(
            vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="reserve",
            attempt_id="att_no_raw", mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd="14.20", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_noraw_1234567890",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T02:59:30Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev_p3, now_utc=t_p2,
        )
    execute_spend_authority_op(
        vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="reserve",
        attempt_id="att_raw_p3", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="14.20", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_rawp3_1234567890",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T02:59:30Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev_p3,
        billing_pre_raw_summary=raw_pre_14, billing_pre_rates=raw_rates_14,
        now_utc=t_p2,
    )
    execute_spend_authority_op(
        vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="claim",
        attempt_id="att_raw_p3", mode="preflight", max_allocation_minutes=10,
        ticket_token="tok_rawp3_1234567890", expected_authority_code_sha256=auth_a,
        modal_app_id="ap-claim-p3", now_utc=t_p2,
    )
    # Terminal marker has modal_app_id=None, proving claim-bound modal_app_id is honored when matching!
    write_volume_terminal_marker(gr_p3, "att_raw_p3", {
        "attempt_id": "att_raw_p3", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 300_000_000_000, "pre_commit_container_s": 300.0, "fatal_error": None,
        "modal_app_id": None,
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    vol_p3.commit()
    execute_spend_authority_op(
        vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="reconcile",
        attempt_id="att_raw_p3", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="hold_unposted_or_unattributable_post_run_billing",
        now_utc=_dt.datetime(2026, 11, 25, 3, 6, 0, tzinfo=_dt.timezone.utc),
    )
    # (3a) Missing `attempt_id` on otherwise valid evidence -> REFUSED!
    ev_no_aid = _make_verified_billing_evidence(lp_p3, "att_raw_p3", cost_str="0.7854", app_id="ap-claim-p3", guard_root=gr_p3)
    ev_no_aid.pop("attempt_id")
    with pytest.raises(RuntimeError, match="billing_evidence.attempt_id"):
        execute_spend_authority_op(
            vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="reconcile",
            attempt_id="att_raw_p3", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_no_aid,
        )
    # (3b) Removing `credits` and `plan_cost` from raw post adjustments (derived intact!) -> REFUSED!
    ev_strip_post = _make_verified_billing_evidence(lp_p3, "att_raw_p3", cost_str="0.7854", app_id="ap-claim-p3", guard_root=gr_p3)
    ev_strip_post["billing_post"]["raw_summary"]["adjustments"].pop("credits")
    ev_strip_post["billing_post"]["raw_summary"]["adjustments"].pop("plan_cost")
    with pytest.raises(RuntimeError, match="adjustments missing credits|without authority-verified"):
        execute_spend_authority_op(
            vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="reconcile",
            attempt_id="att_raw_p3", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_strip_post,
        )
    # (3c) Setting raw PRE `billed_cost="1"` while derived `billed_cost_exact="0"` -> PERMANENT POLICY HOLD + COMMIT!
    ev_bad_pre = _make_verified_billing_evidence(lp_p3, "att_raw_p3", cost_str="0.7854", app_id="ap-claim-p3", guard_root=gr_p3)
    ev_bad_pre["billing_pre"]["raw_summary"]["billed_cost"] = "1"
    commits_pre_3c = vol_p3.commits
    with pytest.raises(ReconcileRejectedAfterAdversePersistError):
        execute_spend_authority_op(
            vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="reconcile",
            attempt_id="att_raw_p3", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_bad_pre,
        )
    assert vol_p3.commits == commits_pre_3c + 1
    st_p3 = execute_spend_authority_op(vol=vol_p3, guard_root=gr_p3, account_ledger=lp_p3, authority_sha=auth_a, op="status")
    assert st_p3["ledger"]["attempts"]["att_raw_p3"]["billing_status"] == "hold_credit_only_policy_violation"
    assert st_p3["ledger"]["attempts"]["att_raw_p3"]["billing_authority_verified"] is False

    # --- 4. P0-4: Rejected finalized replay with invalid disposition (`pending_run` & `not_applicable_zero_dispatch`)
    #        at UNCHANGED cost MUST merge adverse billing violation FIRST, persist HOLD, commit Volume, and block! ---
    for idx_d, bad_disp in enumerate(("pending_run", "not_applicable_zero_dispatch")):
        vol_p4 = _SnapVol21(tmp_path / f"p4_{idx_d}_mnt", tmp_path / f"p4_{idx_d}_bak")
        gr_p4 = vol_p4.mnt / "spend_guard"
        lp_p4 = gr_p4 / "account_spend_ledger.json"
        rev_p4 = execute_spend_authority_op(vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
        execute_spend_authority_op(
            vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="reserve",
            attempt_id="att_p4", mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd="14.20", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p4_123456789012",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T02:59:30Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev_p4,
            billing_pre_raw_summary=raw_pre_14, billing_pre_rates=raw_rates_14,
            now_utc=t_p2,
        )
        execute_spend_authority_op(
            vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="claim",
            attempt_id="att_p4", mode="preflight", max_allocation_minutes=10,
            ticket_token="tok_p4_123456789012", expected_authority_code_sha256=auth_a,
            modal_app_id="ap-att_p4", now_utc=t_p2,
        )
        write_volume_terminal_marker(gr_p4, "att_p4", {
            "attempt_id": "att_p4", "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 300_000_000_000, "pre_commit_container_s": 300.0, "fatal_error": None,
            "modal_app_id": "ap-att_p4",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        vol_p4.commit()
        ev_clean_p4 = _make_verified_billing_evidence(lp_p4, "att_p4", cost_str="0.7854", guard_root=gr_p4)
        execute_spend_authority_op(
            vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="reconcile",
            attempt_id="att_p4", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_clean_p4, now_utc=_dt.datetime(2026, 11, 25, 4, 1, 0, tzinfo=_dt.timezone.utc),
        )
        # Lower replay cost ($0.02 < $0.7854) WITH valid billing_evidence MUST STILL BE REFUSED!
        with pytest.raises(RuntimeError, match="refusing lower replay cost \\$0\\.02"):
            execute_spend_authority_op(
                vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="reconcile",
                attempt_id="att_p4", requested_status="completed_ok", observed_cost_usd="0.02",
                expected_authority_code_sha256=auth_a,
                billing_status="verified_zero_billed_attributed_credit_only",
                billing_evidence=ev_clean_p4, now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
            )
        # Stripping committed raw pre-snapshot fields from an explicit-snapshot ledger row MUST fail as LEDGER CORRUPT!
        saved_bak_json = (vol_p4.bak / "spend_guard" / "account_spend_ledger.json").read_text(encoding="utf-8")
        try:
            corrupt_obj = json.loads(saved_bak_json)
            corrupt_obj["attempts"]["att_p4"].pop("billing_pre_raw_summary_sha256", None)
            corrupt_obj["attempts"]["att_p4"].pop("billing_pre_raw_summary", None)
            (vol_p4.bak / "spend_guard" / "account_spend_ledger.json").write_text(json.dumps(corrupt_obj), encoding="utf-8")
            with pytest.raises(RuntimeError, match="LEDGER CORRUPT.*billing_pre_raw_summary_sha256"):
                execute_spend_authority_op(vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="status")
        finally:
            (vol_p4.bak / "spend_guard" / "account_spend_ledger.json").write_text(saved_bak_json, encoding="utf-8")
        # Replay at UNCHANGED cost $0.7854 with billed_cost="0.01" AND invalid caller disposition!
        ev_adv_p4 = _make_verified_billing_evidence(lp_p4, "att_p4", cost_str="0.7854", guard_root=gr_p4)
        ev_adv_p4["billing_post"]["raw_summary"]["billed_cost"] = "0.01"
        ev_adv_p4["billing_post"]["billed_cost_exact"] = "0.01"
        commits_before_p4 = vol_p4.commits
        with pytest.raises(ReconcileRejectedAfterAdversePersistError):
            execute_spend_authority_op(
                vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="reconcile",
                attempt_id="att_p4", requested_status="completed_ok", observed_cost_usd="0.7854",
                expected_authority_code_sha256=auth_a,
                billing_status=bad_disp,
                billing_evidence=ev_adv_p4,
            )
        assert vol_p4.commits == commits_before_p4 + 1
        st_p4 = execute_spend_authority_op(vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="status")
        row_p4 = st_p4["ledger"]["attempts"]["att_p4"]
        assert row_p4["billing_status"] == "hold_credit_only_policy_violation"
        assert row_p4["billing_authority_verified"] is False
        # Next reserve MUST be blocked by the durably committed HOLD!
        with pytest.raises(RuntimeError, match="billing HOLD|unresolved"):
            execute_spend_authority_op(
                vol=vol_p4, guard_root=gr_p4, account_ledger=lp_p4, authority_sha=auth_a, op="reserve",
                attempt_id="att_p4_next", mode="preflight", max_allocation_minutes=10,
                remaining_free_credit_usd="13.00", caller_budget_cap_usd=11.50,
                observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p4n_12345678901",
                expected_authority_code_sha256=auth_a,
                billing_pre_queried_utc="2026-11-25T04:05:00Z", billing_pre_cycle_month="2026-11",
                billing_pre_ledger_state_sha256=st_p4["ledger_state_sha256"],
                billing_pre_raw_summary=_make_raw_pre_snapshot("13.00")[0],
                billing_pre_rates=live_rates,
                now_utc=_dt.datetime(2026, 11, 25, 4, 6, 0, tzinfo=_dt.timezone.utc),
            )

    # --- 5. Dim 2: Surviving worker retains TemporaryDirectory across exception cleanup + gc.collect() ---
    class _UnkillableProc21:
        def __init__(self) -> None:
            self.pid = 999992
            self.alive = True

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    fake_proc21 = _UnkillableProc21()

    def _fake_spawn21(self_slot: Any) -> None:
        if self_slot.slot_id == 0:
            self_slot.proc = fake_proc21
            self_slot.pid = fake_proc21.pid
            self_slot.startup_ms = 1.0
            return
        raise RuntimeError("simulated slot 1 boot crash (r21)")

    monkeypatch.setattr(_WorkerSlot, "spawn", _fake_spawn21)
    created_tmp21: List[pathlib.Path] = []
    orig_mkdtemp21 = _tempfile.TemporaryDirectory

    class _TrackedTmpDir21(orig_mkdtemp21):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created_tmp21.append(pathlib.Path(self.name))

    monkeypatch.setattr("gateaudit.appworld_pool.tempfile.TemporaryDirectory", _TrackedTmpDir21)
    try:
        caught_msg = ""
        try:
            IsolatedAppWorldPool(num_workers=2, backend="local_sqlite")
        except RuntimeError as e21:
            caught_msg = str(e21)
            # Explicitly drop the exception + traceback so failed pool has ZERO stack references!
            del e21
        assert "survived SIGKILL during unwind" in caught_msg
        _gc.collect()
        _gc.collect()
        assert created_tmp21 and created_tmp21[0].exists(), "TemporaryDirectory was finalized while survivor still alive!"
        assert any(s.proc is fake_proc21 for s in get_unterminated_worker_slots())
        # Once survivor actually dies, pruning MUST release and clean up the orphaned TemporaryDirectory!
        fake_proc21.alive = False
        surv_after_death = get_unterminated_worker_slots()
        assert not any(s.proc is fake_proc21 for s in surv_after_death)
        assert not created_tmp21[0].exists(), "Orphaned TemporaryDirectory was not cleaned up after survivor death!"
    finally:
        fake_proc21.alive = False
        get_unterminated_worker_slots()
        if created_tmp21 and created_tmp21[0].exists():
            _shutil.rmtree(created_tmp21[0], ignore_errors=True)
    monkeypatch.undo()

    # --- 6. Dim 3: Raised post-issuance wire error captures tel_lock telemetry_snapshot in BOTH single & forked! ---
    tok21 = MockTestTokenizer()
    tasks21 = make_synthetic_appworld_split("dev")[:1]
    harnesses21 = make_v2_full_harnesses(max_steps=3, max_generation_tokens=64)[:2]

    # Use a local mock server returning invalid /generate JSON -> triggers SGLangWireError post-issuance!
    from http.server import BaseHTTPRequestHandler as _BHRH, ThreadingHTTPServer as _THS
    import threading as _thr21

    class _ErrHandler(_BHRH):
        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            body = b'{"bad_wire": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    err_srv = _THS(("127.0.0.1", 0), _ErrHandler)
    _thr21.Thread(target=err_srv.serve_forever, daemon=True).start()
    try:
        cli_err = SGLangHTTPClient(f"http://127.0.0.1:{err_srv.server_port}", tokenizer=tok21, request_timeout_s=5.0)
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite") as pool21:
            # (6a) Single-cell runner (`run_single_live_cell`)
            with pytest.raises(ValueError, match="SGLang /generate returned missing/non-str text") as exc_single:
                run_single_live_cell(
                    pool=pool21,
                    slot_index=0,
                    task=tasks21[0],
                    harness=harnesses21[0],
                    tokenizer=tok21,
                    llm=cli_err,
                    step_timeout_s=5.0,
                    task_timeout_s=15.0,
                )
            snap_s = getattr(exc_single.value, "telemetry_snapshot", None)
            assert isinstance(snap_s, dict)
            assert snap_s["status"] == "exception"
            assert snap_s["llm_calls_issued"] == 1
            assert snap_s["llm_calls_completed"] == 0
            assert snap_s["llm_calls_failed"] == 1
            assert snap_s["llm_calls_outstanding"] == 0
            assert snap_s["has_unknown_llm_usage"] is True
            assert snap_s["prompt_tokens_total"] is None
            assert snap_s["completion_tokens_total"] is None
            assert snap_s["kv_cached_tokens_total"] is None

            # (6b) Forked cohort runner (`run_parallel_forked_cohort`)
            with pytest.raises(ValueError, match="SGLang /generate returned missing/non-str text") as exc_fork:
                run_parallel_forked_cohort(
                    pool=pool21,
                    tasks=tasks21,
                    harnesses=harnesses21,
                    tokenizer=tok21,
                    llm=cli_err,
                    step_timeout_s=5.0,
                    task_timeout_s=15.0,
                )
            snap_f = getattr(exc_fork.value, "telemetry_snapshot", None)
            assert isinstance(snap_f, dict)
            assert snap_f["status"] == "exception"
            assert snap_f["llm_calls_issued"] == 1
            assert snap_f["llm_calls_completed"] == 0
            assert snap_f["llm_calls_failed"] == 1
            assert snap_f["llm_calls_outstanding"] == 0
            assert snap_f["has_unknown_llm_usage"] is True
            assert snap_f["prompt_tokens_total"] is None
            assert snap_f["completion_tokens_total"] is None
            assert snap_f["kv_cached_tokens_total"] is None
    finally:
        err_srv.shutdown()
        err_srv.server_close()


def test_s2_r23_regressions_claim_hour_window_committed_baseline_unrecognized_disp_and_abort_contradiction(
    tmp_path: pathlib.Path,
) -> None:
    """
    Exact regressions for ALL S2-R23 blind-audit P0 blockers:
      1. P0-1: Authority derives required hours from durable `alloc_start_utc` + `claimed_utc` +
         client-return end bound; submitting `resource_window_started_utc="10:00:00Z"` when
         claimed at `09:58:00Z` with only `10:00Z` report rows MUST HOLD (both with and without
         `alloc_start_utc` on the terminal marker), while supplying both `09:00Z` + `10:00Z` clears.
      2. P0-2: Baseline post-run deltas ALWAYS derive from the ledger-committed `billing_pre_raw_summary`;
         submitting a mismatched pre-summary $11 higher cannot reduce a $12 exposure to $8.9536 or
         downgrade `hold_cumulative_budget_ceiling_exceeded` to `hold_unverifiable_post_run_billing`.
      3. P0-3: Unrecognized caller `billing_status` OR unrecognized `requested_status` on replay
         STILL persists & commits independently verified adverse billing HOLD/exposure BEFORE raising
         `ReconcileRejectedAfterAdversePersistError` and blocking subsequent admissions!
      4. P0-4: Initial `aborted_before_dispatch` applies the EXACT same contradiction checks as
         replay BEFORE revoking any ticket (contradictory `billing_status` or supplied
         `billing_evidence` refuses, leaves ticket intact and reservation blocking without
         attributing workspace charges to the unclaimed attempt).
    """
    import copy as _copy
    import datetime as _dt
    import shutil as _shutil
    from decimal import Decimal as _Dec
    from gateaudit.spend_guard import (
        ReconcileRejectedAfterAdversePersistError,
        execute_spend_authority_op,
    )

    auth_a = "d" * 64
    live_rates = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.04730", "mem_gib_hour_cost": "0.00800"}

    class _SnapVol23:
        def __init__(self, mnt_dir: pathlib.Path, bak_dir: pathlib.Path) -> None:
            self.mnt = mnt_dir
            self.bak = bak_dir
            self.commits = 0
            self.mnt.mkdir(parents=True, exist_ok=True)
            self.bak.mkdir(parents=True, exist_ok=True)

        def reload(self) -> None:
            if self.mnt.exists():
                _shutil.rmtree(self.mnt)
            _shutil.copytree(self.bak, self.mnt)

        def commit(self) -> None:
            if self.bak.exists():
                _shutil.rmtree(self.bak)
            _shutil.copytree(self.mnt, self.bak)
            self.commits += 1

    # --- 1. P0-1: Paired claim-hour boundary test (claim 09:58Z, terminal 10:10Z, return 10:13Z) ---
    for with_alloc_start in (True, False):
        vol1 = _SnapVol23(tmp_path / f"p1_{with_alloc_start}_mnt", tmp_path / f"p1_{with_alloc_start}_bak")
        gr1 = vol1.mnt / "spend_guard"
        lp1 = gr1 / "account_spend_ledger.json"
        rev1 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
        raw_pre_1413, raw_rates_1413 = _make_raw_pre_snapshot("14.13")
        t_res = _dt.datetime(2026, 11, 25, 9, 57, 30, tzinfo=_dt.timezone.utc)
        t_claim = _dt.datetime(2026, 11, 25, 9, 58, 0, tzinfo=_dt.timezone.utc)
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
            attempt_id="att_hr_bnd", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="14.13", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_hrbnd_1234567890",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T09:57:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev1,
            billing_pre_raw_summary=raw_pre_1413, billing_pre_rates=raw_rates_1413,
            now_utc=t_res,
        )
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="claim",
            attempt_id="att_hr_bnd", mode="path_d_pilot", max_allocation_minutes=114,
            ticket_token="tok_hrbnd_1234567890", expected_authority_code_sha256=auth_a,
            modal_app_id="ap-hr-bnd", now_utc=t_claim,
        )
        tm_payload = {
            "attempt_id": "att_hr_bnd", "mode": "path_d_pilot", "owner_claimed": True,
            "terminal_utc": "2026-11-25T10:10:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 720_000_000_000, "pre_commit_container_s": 720.0, "fatal_error": None,
            "modal_app_id": "ap-hr-bnd",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        }
        if with_alloc_start:
            tm_payload["alloc_start_utc"] = "2026-11-25T09:58:00Z"
        write_volume_terminal_marker(gr1, "att_hr_bnd", tm_payload)
        vol1.commit()
        init_rec1 = execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="att_hr_bnd", requested_status="completed_ok", observed_cost_usd="8.9536",
            expected_authority_code_sha256=auth_a,
            billing_status="hold_unposted_or_unattributable_post_run_billing",
            now_utc=_dt.datetime(2026, 11, 25, 10, 14, 0, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        if not with_alloc_start:
            # S2-R24 P0-1: Missing alloc_start_utc MUST fail clean v2 settlement (unverified_stop,
            # full exposure retained) and CANNOT clear billing even with both 09:00Z & 10:00Z rows!
            assert init_rec1["status"] == "unverified_stop"
            assert init_rec1["reconciled_cost_usd"] == 8.9536
            ev_both_miss = _make_verified_billing_evidence(lp1, "att_hr_bnd", cost_str="1.00", app_id="ap-hr-bnd", guard_root=gr1)
            ev_both_miss["run_started_utc"] = "2026-11-25T09:57:50Z"
            ev_both_miss["run_finished_utc"] = "2026-11-25T10:13:00Z"
            ev_both_miss["resource_window_started_utc"] = "2026-11-25T09:58:00Z"
            ev_both_miss["resource_window_finished_utc"] = "2026-11-25T10:10:00Z"
            ev_both_miss["billing_report_rows"] = [
                {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T09:00:00", "resource": "H100", "cost": "0.10"},
                {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T09:00:00", "resource": "CPU", "cost": "0.01"},
                {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T09:00:00", "resource": "Memory", "cost": "0.01"},
                {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "H100", "cost": "0.86"},
                {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "CPU", "cost": "0.01"},
                {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "Memory", "cost": "0.01"},
            ]
            rec_miss = execute_spend_authority_op(
                vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
                attempt_id="att_hr_bnd", requested_status="completed_ok", observed_cost_usd="8.9536",
                expected_authority_code_sha256=auth_a,
                billing_status="verified_zero_billed_attributed_credit_only",
                billing_evidence=ev_both_miss, now_utc=_dt.datetime(2026, 11, 25, 11, 1, 10, tzinfo=_dt.timezone.utc),
            )["reconciliation"]
            assert rec_miss["status"] == "unverified_stop"
            assert rec_miss["billing_status"] != "verified_zero_billed_attributed_credit_only"
            continue
        assert init_rec1["status"] == "completed_ok"
        # Build evidence covering ONLY the 10:00Z hour (missing 09:00Z!)
        ev_only10 = _make_verified_billing_evidence(lp1, "att_hr_bnd", cost_str="1.00", app_id="ap-hr-bnd", guard_root=gr1)
        ev_only10["run_started_utc"] = "2026-11-25T09:57:50Z"
        ev_only10["run_finished_utc"] = "2026-11-25T10:13:00Z"
        ev_only10["billing_report_rows"] = [
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "H100", "cost": "0.98"},
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "CPU", "cost": "0.01"},
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "Memory", "cost": "0.01"},
        ]
        # (1a) Honest resource_window_started_utc=09:58:00Z -> MUST HOLD (missing 09:00Z hour)
        ev_0958 = _copy.deepcopy(ev_only10)
        ev_0958["resource_window_started_utc"] = "2026-11-25T09:58:00Z"
        ev_0958["resource_window_finished_utc"] = "2026-11-25T10:10:00Z"
        with pytest.raises(RuntimeError, match="without authority-verified"):
            execute_spend_authority_op(
                vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
                attempt_id="att_hr_bnd", requested_status="completed_ok", observed_cost_usd="8.9536",
                expected_authority_code_sha256=auth_a,
                billing_status="verified_zero_billed_attributed_credit_only",
                billing_evidence=ev_0958, now_utc=_dt.datetime(2026, 11, 25, 11, 1, 0, tzinfo=_dt.timezone.utc),
            )
        # (1b) Shifted resource_window_started_utc=10:00:00Z MUST ALSO HOLD (cannot omit claimed 09:00Z hour!)
        ev_1000 = _copy.deepcopy(ev_only10)
        ev_1000["resource_window_started_utc"] = "2026-11-25T10:00:00Z"
        ev_1000["resource_window_finished_utc"] = "2026-11-25T10:10:00Z"
        with pytest.raises(RuntimeError, match="alloc_start_utc|postdates durable container|without authority-verified"):
            execute_spend_authority_op(
                vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
                attempt_id="att_hr_bnd", requested_status="completed_ok", observed_cost_usd="8.9536",
                expected_authority_code_sha256=auth_a,
                billing_status="verified_zero_billed_attributed_credit_only",
                billing_evidence=ev_1000, now_utc=_dt.datetime(2026, 11, 25, 11, 1, 5, tzinfo=_dt.timezone.utc),
            )
        # (1c) Supplying BOTH 09:00Z and 10:00Z rows with honest 09:58:00Z start -> CLEARS cleanly!
        ev_both = _copy.deepcopy(ev_0958)
        ev_both["billing_report_rows"] = [
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T09:00:00", "resource": "H100", "cost": "0.10"},
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T09:00:00", "resource": "CPU", "cost": "0.01"},
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T09:00:00", "resource": "Memory", "cost": "0.01"},
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "H100", "cost": "0.86"},
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "CPU", "cost": "0.01"},
            {"object_id": "ap-hr-bnd", "interval_start": "2026-11-25T10:00:00", "resource": "Memory", "cost": "0.01"},
        ]
        rec_ok_hr = execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="att_hr_bnd", requested_status="completed_ok", observed_cost_usd="8.9536",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_both, now_utc=_dt.datetime(2026, 11, 25, 11, 1, 10, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec_ok_hr["billing_status"] == "verified_zero_billed_attributed_credit_only"

    # --- 2. P0-2: Mismatched pre-run snapshot MUST NOT reduce $12 exposure or weaken cumulative-ceiling HOLD ---
    vol2 = _SnapVol23(tmp_path / "p2_mnt", tmp_path / "p2_bak")
    gr2 = vol2.mnt / "spend_guard"
    lp2 = gr2 / "account_spend_ledger.json"
    rev2 = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
    raw_pre_1587, raw_rates_1587 = _make_raw_pre_snapshot("14.13")  # used = $15.87
    t2_0 = _dt.datetime(2026, 11, 25, 10, 0, 0, tzinfo=_dt.timezone.utc)
    execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reserve",
        attempt_id="att_base_p2", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd="14.13", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_bp2_12345678901",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T09:59:30Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev2,
        billing_pre_raw_summary=raw_pre_1587, billing_pre_rates=raw_rates_1587,
        now_utc=t2_0,
    )
    execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="claim",
        attempt_id="att_base_p2", mode="path_d_pilot", max_allocation_minutes=114,
        ticket_token="tok_bp2_12345678901", expected_authority_code_sha256=auth_a,
        modal_app_id="ap-base-p2", now_utc=t2_0,
    )
    write_volume_terminal_marker(gr2, "att_base_p2", {
        "attempt_id": "att_base_p2", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T10:00:00Z", "terminal_utc": "2026-11-25T10:30:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 1_800_000_000_000, "pre_commit_container_s": 1800.0, "fatal_error": None,
        "modal_app_id": "ap-base-p2",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    vol2.commit()
    # Post-summary increases metered/compute/credits by $12 ($15.87 -> $27.87), zero app rows.
    # Caller submits a mismatched pre-summary $11 higher ($26.87)!
    ev_mism_pre = _make_verified_billing_evidence(lp2, "att_base_p2", cost_str="12.00", app_id="ap-base-p2", guard_root=gr2)
    ev_mism_pre["billing_report_rows"] = []
    bad_raw_pre_2687 = _make_raw_pre_snapshot("3.13")[0]  # used = $26.87 (+$11 above committed $15.87!)
    bad_b_pre = parse_and_validate_modal_billing(
        bad_raw_pre_2687, raw_rates_1587, platform_timeout_s=6840,
        now_utc=_dt.datetime(2026, 11, 25, 9, 59, 30, tzinfo=_dt.timezone.utc),
    )
    bad_b_pre["queried_started_utc"] = "2026-11-25T09:59:30Z"
    ev_mism_pre["billing_pre"] = bad_b_pre
    commits_pre_p2 = vol2.commits
    with pytest.raises(ReconcileRejectedAfterAdversePersistError):
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
            attempt_id="att_base_p2", requested_status="completed_ok", observed_cost_usd="8.9536",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_mism_pre, now_utc=_dt.datetime(2026, 11, 25, 11, 1, 0, tzinfo=_dt.timezone.utc),
        )
    assert vol2.commits == commits_pre_p2 + 1
    st2 = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="status")
    row2 = st2["ledger"]["attempts"]["att_base_p2"]
    assert _Dec(row2["reconciled_cost_usd_exact"]) == _Dec("12")
    assert row2["billing_status"] == "hold_cumulative_budget_ceiling_exceeded"
    assert row2["billing_authority_verified"] is False

    # --- 3. P0-3: Unrecognized billing_status AND unrecognized requested_status still persist & commit HOLD! ---
    for case_kind in ("unrecognized_billing_status", "unrecognized_requested_status"):
        vol3 = _SnapVol23(tmp_path / f"p3_{case_kind}_mnt", tmp_path / f"p3_{case_kind}_bak")
        gr3 = vol3.mnt / "spend_guard"
        lp3 = gr3 / "account_spend_ledger.json"
        rev3 = execute_spend_authority_op(vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
        raw_pre_1420, raw_rates_1420 = _make_raw_pre_snapshot("14.20")
        t3_0 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
        execute_spend_authority_op(
            vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="reserve",
            attempt_id="att_unrec", mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd="14.20", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_unr_12345678901",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T02:59:30Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev3,
            billing_pre_raw_summary=raw_pre_1420, billing_pre_rates=raw_rates_1420,
            now_utc=t3_0,
        )
        execute_spend_authority_op(
            vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="claim",
            attempt_id="att_unrec", mode="preflight", max_allocation_minutes=10,
            ticket_token="tok_unr_12345678901", expected_authority_code_sha256=auth_a,
            modal_app_id="ap-unrec", now_utc=t3_0,
        )
        write_volume_terminal_marker(gr3, "att_unrec", {
            "attempt_id": "att_unrec", "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 300_000_000_000, "pre_commit_container_s": 300.0, "fatal_error": None,
            "modal_app_id": "ap-unrec",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        vol3.commit()
        ev_ok3 = _make_verified_billing_evidence(lp3, "att_unrec", cost_str="0.7854", guard_root=gr3)
        execute_spend_authority_op(
            vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="reconcile",
            attempt_id="att_unrec", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_ok3, now_utc=_dt.datetime(2026, 11, 25, 4, 1, 0, tzinfo=_dt.timezone.utc),
        )
        ev_paid3 = _make_verified_billing_evidence(lp3, "att_unrec", cost_str="0.7854", guard_root=gr3)
        ev_paid3["billing_post"]["raw_summary"]["billed_cost"] = "0.01"
        ev_paid3["billing_post"]["billed_cost_exact"] = "0.01"
        commits_pre_3 = vol3.commits
        with pytest.raises(ReconcileRejectedAfterAdversePersistError):
            execute_spend_authority_op(
                vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="reconcile",
                attempt_id="att_unrec",
                requested_status=("bogus_compute_status" if case_kind == "unrecognized_requested_status" else "completed_ok"),
                observed_cost_usd="0.7854",
                expected_authority_code_sha256=auth_a,
                billing_status=("bogus_disposition_xyz" if case_kind == "unrecognized_billing_status" else "verified_zero_billed_attributed_credit_only"),
                billing_evidence=ev_paid3,
            )
        assert vol3.commits == commits_pre_3 + 1
        st3 = execute_spend_authority_op(vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="status")
        row3 = st3["ledger"]["attempts"]["att_unrec"]
        assert row3["billing_status"] == "hold_credit_only_policy_violation"
        assert row3["billing_authority_verified"] is False
        with pytest.raises(RuntimeError, match="billing HOLD|unresolved"):
            execute_spend_authority_op(
                vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="reserve",
                attempt_id="att_unrec_next", mode="preflight", max_allocation_minutes=10,
                remaining_free_credit_usd="13.00", caller_budget_cap_usd=11.50,
                observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_unrn_1234567890",
                expected_authority_code_sha256=auth_a,
                billing_pre_queried_utc="2026-11-25T04:05:00Z", billing_pre_cycle_month="2026-11",
                billing_pre_ledger_state_sha256=st3["ledger_state_sha256"],
                billing_pre_raw_summary=_make_raw_pre_snapshot("13.00")[0],
                billing_pre_rates=live_rates,
                now_utc=_dt.datetime(2026, 11, 25, 4, 6, 0, tzinfo=_dt.timezone.utc),
            )

    # --- 4. P0-4: Initial aborted_before_dispatch & replay apply IDENTICAL contradiction rules ---
    vol4 = _SnapVol23(tmp_path / "p4_mnt", tmp_path / "p4_bak")
    gr4 = vol4.mnt / "spend_guard"
    lp4 = gr4 / "account_spend_ledger.json"
    rev4 = execute_spend_authority_op(vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
    raw_pre_1420, raw_rates_1420 = _make_raw_pre_snapshot("14.20")
    t4_0 = _dt.datetime(2026, 11, 25, 5, 0, 0, tzinfo=_dt.timezone.utc)
    execute_spend_authority_op(
        vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="reserve",
        attempt_id="att_abort_c", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="14.20", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_abc_12345678901",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T04:59:30Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev4,
        billing_pre_raw_summary=raw_pre_1420, billing_pre_rates=raw_rates_1420,
        now_utc=t4_0,
    )
    fake_paid_ev = {"attempt_id": "att_abort_c", "billing_post": {"raw_summary": {"billed_cost": "0.05"}}}
    # (4a) Contradictory billing_status + nonzero billed_evidence on INITIAL abort -> MUST REFUSE BEFORE revoking ticket!
    with pytest.raises(RuntimeError, match="RECONCILE REFUSED.*aborted_before_dispatch"):
        execute_spend_authority_op(
            vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="reconcile",
            attempt_id="att_abort_c", requested_status="aborted_before_dispatch", observed_cost_usd="0",
            expected_authority_code_sha256=auth_a,
            dispatch_confirmed_not_started=True,
            billing_status="hold_credit_only_policy_violation",
            billing_evidence=fake_paid_ev,
        )
    # (4b) Contradictory billing_evidence alone on INITIAL abort -> MUST ALSO REFUSE!
    with pytest.raises(RuntimeError, match="RECONCILE REFUSED.*aborted_before_dispatch"):
        execute_spend_authority_op(
            vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="reconcile",
            attempt_id="att_abort_c", requested_status="aborted_before_dispatch", observed_cost_usd="0",
            expected_authority_code_sha256=auth_a,
            dispatch_confirmed_not_started=True,
            billing_status="not_applicable_zero_dispatch",
            billing_evidence=fake_paid_ev,
        )
    # Ticket MUST still be intact, reservation STILL blocking, and zero charges attributed!
    st4 = execute_spend_authority_op(vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="status")
    assert (gr4 / "tickets" / "att_abort_c.json").is_file()
    assert st4["ledger"]["attempts"]["att_abort_c"]["status"] == "reserved"
    assert st4["ledger"]["attempts"]["att_abort_c"]["reconciled_cost_usd"] is None
    # Clean abort succeeds, AND replaying the finalized abort with contradictory evidence STILL refuses identically!
    execute_spend_authority_op(
        vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="reconcile",
        attempt_id="att_abort_c", requested_status="aborted_before_dispatch", observed_cost_usd="0",
        expected_authority_code_sha256=auth_a,
        dispatch_confirmed_not_started=True,
        billing_status="not_applicable_zero_dispatch",
    )
    assert not (gr4 / "tickets" / "att_abort_c.json").exists()
    with pytest.raises(RuntimeError, match="RECONCILE REFUSED.*aborted_before_dispatch"):
        execute_spend_authority_op(
            vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="reconcile",
            attempt_id="att_abort_c", requested_status="aborted_before_dispatch", observed_cost_usd="0",
            expected_authority_code_sha256=auth_a,
            dispatch_confirmed_not_started=True,
            billing_status="not_applicable_zero_dispatch",
            billing_evidence=fake_paid_ev,
        )






def test_s2_r24_regressions_mandatory_alloc_start_monotonic_window_stale_clearance_malformed_scalar_teardown_exc_and_telemetry(
    tmp_path: pathlib.Path,
) -> None:
    """
    Exact regressions for ALL S2-R24 blind-audit P0 blockers + Dim 3 failure telemetry:
      1. P0-1: A v2 owner terminal marker missing `alloc_start_utc` OR with `alloc_start_utc=None`
         (including when allocation started in 09:58Z and claim occurred in 10:01Z!) MUST fail
         clean v2 settlement (`unverified_stop`, full exposure retained) and CANNOT clear billing.
      2. P0-2: Observed client-return end bound is persisted monotonically (`billing_window_end_utc`)
         on the ledger row (including on HOLD); a replay shrinking `run_finished_utc` from `04:00:01Z`
         to `03:59:59Z` STILL requires closed `04:00Z` evidence and CANNOT clear.
      3. P0-3: Starting from a verified `$0.7854` preflight, replaying `observed_cost_usd="1.25"` with
         NO new billing evidence immediately persists `$1.25`, invalidates `billing_authority_verified=False`,
         clears stale verification timestamps, transitions to HOLD, and BLOCKS subsequent admissions
         until fresh evidence reconciles `$1.25`.
      4. P0-4: Submitting a malformed caller scalar (`observed_cost_usd="NaN"`, `None`, or non-bool
         `dispatch_confirmed_not_started`) together with valid adverse `billing_evidence` (raw
         `billed_cost="0.01"`) STILL persists & commits `hold_credit_only_policy_violation` BEFORE
         raising `ReconcileRejectedAfterAdversePersistError` and blocks subsequent admissions.
      5. P0-5: A still-live stub worker whose `terminate()`/`kill()`/`is_alive()` raises `PermissionError`
         during constructor unwind AND during `pool.close()` (with multiple slots) treats death as
         unconfirmed, retains handle + `TemporaryDirectory` owner across `gc.collect()`, continues
         tearing down remaining slots, reports affected slots together, and cleans up the directory
         only after confirmed death.
      6. Dim 3: Independent cohort timeout preserves `err.telemetry_snapshot` (`issued=1, completed=0,
         failed=0, outstanding=1, prompt_tokens_total=None, has_unknown_llm_usage=True`), AND a forked
         group `[C0, C3]` with a failing OR timed-out C3 summarizer preserves C3's summarizer usage
         (`summarizer_calls_issued >= 1`, `has_unknown_summarizer_usage=True`, and
         `per_harness_summarizer_telemetry["C3"]`) on BOTH raised-exception and timeout paths.
    """
    import copy as _copy
    import datetime as _dt
    from decimal import Decimal
    import gc as _gc
    import shutil as _shutil
    import threading as _th
    import time as _time
    import weakref as _weakref
    from gateaudit.appworld_pool import (
        IsolatedAppWorldPool,
        TaskDescriptor,
        _PROCESS_CB_LOCK,
        _PROCESS_UNTERMINATED_WORKERS,
        get_unterminated_worker_slots,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig
    from gateaudit.live_sglang import (
        run_parallel_forked_cohort,
        run_parallel_independent_cohort,
    )
    from gateaudit.spend_guard import (
        ReconcileRejectedAfterAdversePersistError,
        TERMINAL_MARKER_VERSION,
        _validate_owner_terminal_marker,
        execute_spend_authority_op,
    )

    auth_a = "e" * 64

    class _SnapVol24:
        def __init__(self, mnt_dir: pathlib.Path, bak_dir: pathlib.Path) -> None:
            self.mnt = mnt_dir
            self.bak = bak_dir
            self.commits = 0
            self.mnt.mkdir(parents=True, exist_ok=True)
            self.bak.mkdir(parents=True, exist_ok=True)

        def reload(self) -> None:
            if self.mnt.exists():
                _shutil.rmtree(self.mnt)
            _shutil.copytree(self.bak, self.mnt)

        def commit(self) -> None:
            if self.bak.exists():
                _shutil.rmtree(self.bak)
            _shutil.copytree(self.mnt, self.bak)
            self.commits += 1

    # --- 1. P0-1: Missing or null `alloc_start_utc` MUST fail v2 validation & block clearance ---
    base_tm = {
        "version": TERMINAL_MARKER_VERSION,
        "attempt_id": "att_p01",
        "mode": "preflight",
        "owner_claimed": True,
        "terminal_utc": "2026-11-25T10:04:00Z",
        "ok": True,
        "driver_rc": 0,
        "driver_timed_out": False,
        "final_summary_present": True,
        "pre_commit_container_ns": 180_000_000_000,
        "pre_commit_container_s": 180.0,
        "fatal_error": None,
        "driver_pg_verified_dead": True,
        "sglang_pg_verified_dead": True,
        "teardown_error": None,
        "modal_app_id": "ap-p01",
    }
    ok_absent, rsn_absent, _ = _validate_owner_terminal_marker(base_tm, attempt_id="att_p01", expected_mode="preflight")
    assert ok_absent is False and "alloc_start_utc" in rsn_absent
    tm_null = dict(base_tm, alloc_start_utc=None)
    ok_null, rsn_null, _ = _validate_owner_terminal_marker(tm_null, attempt_id="att_p01", expected_mode="preflight")
    assert ok_null is False and "alloc_start_utc" in rsn_null

    # End-to-end across hour boundary: allocation in 09:58Z, claim in 10:01Z, marker omits/nulls alloc_start_utc
    for variant_name, alloc_val in (("absent", "__OMIT__"), ("null", None)):
        vol1 = _SnapVol24(tmp_path / f"p1_{variant_name}_mnt", tmp_path / f"p1_{variant_name}_bak")
        gr1 = vol1.mnt / "spend_guard"
        lp1 = gr1 / "account_spend_ledger.json"
        rev1 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
        raw_pre, raw_rates = _make_raw_pre_snapshot("14.12")
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
            attempt_id="att_p01", mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd="14.12", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p01_1234567890",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T09:57:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev1,
            billing_pre_raw_summary=raw_pre, billing_pre_rates=raw_rates,
            now_utc=_dt.datetime(2026, 11, 25, 9, 57, 30, tzinfo=_dt.timezone.utc),
        )
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="claim",
            attempt_id="att_p01", mode="preflight", max_allocation_minutes=10,
            ticket_token="tok_p01_1234567890", expected_authority_code_sha256=auth_a,
            modal_app_id="ap-p01", now_utc=_dt.datetime(2026, 11, 25, 10, 1, 0, tzinfo=_dt.timezone.utc),
        )
        tm_write = dict(base_tm)
        if alloc_val != "__OMIT__":
            tm_write["alloc_start_utc"] = alloc_val
        write_volume_terminal_marker(gr1, "att_p01", tm_write)
        vol1.commit()
        ev_10_only = _make_verified_billing_evidence(lp1, "att_p01", cost_str="0.7854", app_id="ap-p01", guard_root=gr1)
        ev_10_only["run_started_utc"] = "2026-11-25T09:57:40Z"
        ev_10_only["run_finished_utc"] = "2026-11-25T10:04:30Z"
        ev_10_only["billing_report_rows"] = [
            {"object_id": "ap-p01", "interval_start": "2026-11-25T10:00:00", "resource": "H100", "cost": "0.7654"},
            {"object_id": "ap-p01", "interval_start": "2026-11-25T10:00:00", "resource": "CPU", "cost": "0.0100"},
            {"object_id": "ap-p01", "interval_start": "2026-11-25T10:00:00", "resource": "Memory", "cost": "0.0100"},
        ]
        rec_p1 = execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="att_p01", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_10_only,
            now_utc=_dt.datetime(2026, 11, 25, 11, 1, 0, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec_p1["status"] == "unverified_stop"
        assert rec_p1["reconciled_cost_usd"] == 0.7854
        assert rec_p1["billing_status"] != "verified_zero_billed_attributed_credit_only"

    # --- 2. P0-2: Replay MUST NOT shrink previously observed client-return hour (04:00:01Z -> 03:59:59Z) ---
    vol2 = _SnapVol24(tmp_path / "p2_mnt", tmp_path / "p2_bak")
    gr2 = vol2.mnt / "spend_guard"
    lp2 = gr2 / "account_spend_ledger.json"
    rev2 = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
    raw_pre2, raw_rates2 = _make_raw_pre_snapshot("14.12")
    execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reserve",
        attempt_id="att_p02", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="14.12", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p02_1234567890",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T03:54:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev2,
        billing_pre_raw_summary=raw_pre2, billing_pre_rates=raw_rates2,
        now_utc=_dt.datetime(2026, 11, 25, 3, 54, 30, tzinfo=_dt.timezone.utc),
    )
    execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="claim",
        attempt_id="att_p02", mode="preflight", max_allocation_minutes=10,
        ticket_token="tok_p02_1234567890", expected_authority_code_sha256=auth_a,
        modal_app_id="ap-p02", now_utc=_dt.datetime(2026, 11, 25, 3, 55, 0, tzinfo=_dt.timezone.utc),
    )
    write_volume_terminal_marker(gr2, "att_p02", {
        "attempt_id": "att_p02", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:55:00Z", "terminal_utc": "2026-11-25T03:59:59Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 299_000_000_000, "pre_commit_container_s": 299.0, "fatal_error": None,
        "modal_app_id": "ap-p02",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    vol2.commit()
    ev_p2_first = _make_verified_billing_evidence(lp2, "att_p02", cost_str="0.7854", app_id="ap-p02", guard_root=gr2)
    ev_p2_first["run_started_utc"] = "2026-11-25T03:54:50Z"
    ev_p2_first["run_finished_utc"] = "2026-11-25T04:00:01Z"
    ev_p2_first["resource_window_started_utc"] = "2026-11-25T03:55:00Z"
    ev_p2_first["resource_window_finished_utc"] = "2026-11-25T03:59:59Z"
    # Post query at 04:01:00Z (03:00Z closed, 04:00Z STILL OPEN and missing from rows!)
    ev_p2_first["billing_post"]["queried_started_utc"] = "2026-11-25T04:01:00Z"
    ev_p2_first["billing_post"]["queried_utc"] = "2026-11-25T04:01:02Z"
    ev_p2_first["billing_report_rows"] = [
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.7654"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.0100"},
    ]
    rec_p2_hold = execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
        attempt_id="att_p02", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="hold_unposted_or_unattributable_post_run_billing",
        billing_evidence=ev_p2_first,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_p2_hold["status"] == "completed_ok"
    assert rec_p2_hold["billing_status"] == "hold_unposted_or_unattributable_post_run_billing"
    assert rec_p2_hold["billing_window_end_utc"] == "2026-11-25T04:00:01Z"

    # Now replay changing ONLY run_finished_utc from 04:00:01Z -> 03:59:59Z while 04:00Z is still open -> MUST REFUSE!
    ev_p2_shrunk = _copy.deepcopy(ev_p2_first)
    ev_p2_shrunk["run_finished_utc"] = "2026-11-25T03:59:59Z"
    with pytest.raises(RuntimeError, match="shrinks previously observed|without authority-verified"):
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
            attempt_id="att_p02", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_p2_shrunk,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
        )
    st_p2_mid = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="status")
    assert st_p2_mid["ledger"]["attempts"]["att_p02"]["billing_status"] != "verified_zero_billed_attributed_credit_only"
    assert st_p2_mid["ledger"]["attempts"]["att_p02"]["billing_window_end_utc"] == "2026-11-25T04:00:01Z"

    # After 04:00Z closes (05:01:00Z) with BOTH 03:00Z and 04:00Z rows and honest 04:00:01Z end -> CLEARS cleanly!
    ev_p2_closed = _copy.deepcopy(ev_p2_first)
    ev_p2_closed["billing_post"]["queried_started_utc"] = "2026-11-25T05:01:00Z"
    ev_p2_closed["billing_post"]["queried_utc"] = "2026-11-25T05:01:02Z"
    ev_p2_closed["billing_report_rows"] = [
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.7354"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T04:00:00", "resource": "H100", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T04:00:00", "resource": "CPU", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T04:00:00", "resource": "Memory", "cost": "0.0100"},
    ]
    rec_p2_ok = execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
        attempt_id="att_p02", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_p2_closed,
        now_utc=_dt.datetime(2026, 11, 25, 5, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_p2_ok["billing_status"] == "verified_zero_billed_attributed_credit_only"
    assert rec_p2_ok["billing_authority_verified"] is True

    # --- 3. P0-3: Higher exposure replay without fresh evidence MUST invalidate stale clearance ---
    # Replaying observed_cost_usd="1.25" with billing_status="verified_zero_billed_attributed_credit_only" and NO evidence:
    with pytest.raises(ReconcileRejectedAfterAdversePersistError, match="without authority-verified"):
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
            attempt_id="att_p02", requested_status="completed_ok", observed_cost_usd="1.25",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=None,
            now_utc=_dt.datetime(2026, 11, 25, 5, 2, 0, tzinfo=_dt.timezone.utc),
        )
    st_p3 = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="status")
    row_p3 = st_p3["ledger"]["attempts"]["att_p02"]
    assert row_p3["reconciled_cost_usd_exact"] == "1.25"
    assert row_p3["billing_authority_verified"] is False
    assert row_p3["billing_status"] != "verified_zero_billed_attributed_credit_only"
    assert "billing_verified_post_queried_utc" not in row_p3
    # Subsequent preflight MUST now be BLOCKED!
    raw_pre_next, raw_rates_next = _make_raw_pre_snapshot("13.00")
    with pytest.raises(RuntimeError, match="BILLING GUARD REFUSED"):
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reserve",
            attempt_id="att_p03_blocked", mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd="13.00", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p03_blk_12345678",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T05:03:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st_p3["ledger_state_sha256"],
            billing_pre_raw_summary=raw_pre_next, billing_pre_rates=raw_rates_next,
            now_utc=_dt.datetime(2026, 11, 25, 5, 3, 10, tzinfo=_dt.timezone.utc),
        )

    # Also test billing_status=None on an already-verified row with higher cost ("1.50") -> MUST ALSO invalidate!
    ev_p2_125 = _make_verified_billing_evidence(lp2, "att_p02", cost_str="1.25", app_id="ap-p02", guard_root=gr2)
    ev_p2_125["run_started_utc"] = "2026-11-25T03:54:50Z"
    ev_p2_125["run_finished_utc"] = "2026-11-25T04:00:01Z"
    ev_p2_125["resource_window_started_utc"] = "2026-11-25T03:55:00Z"
    ev_p2_125["resource_window_finished_utc"] = "2026-11-25T03:59:59Z"
    ev_p2_125["billing_post"]["queried_started_utc"] = "2026-11-25T05:04:00Z"
    ev_p2_125["billing_post"]["queried_utc"] = "2026-11-25T05:04:02Z"
    ev_p2_125["billing_report_rows"] = [
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "1.2000"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T04:00:00", "resource": "H100", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T04:00:00", "resource": "CPU", "cost": "0.0100"},
        {"object_id": "ap-p02", "interval_start": "2026-11-25T04:00:00", "resource": "Memory", "cost": "0.0100"},
    ]
    rec_p3_reverified = execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
        attempt_id="att_p02", requested_status="completed_ok", observed_cost_usd="1.25",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_p2_125,
        now_utc=_dt.datetime(2026, 11, 25, 5, 4, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_p3_reverified["billing_status"] == "verified_zero_billed_attributed_credit_only"
    assert rec_p3_reverified["billing_authority_verified"] is True
    # Evidence-free higher cost with billing_status=None MUST STILL invalidate stale clearance!
    rec_p3_none = execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
        attempt_id="att_p02", requested_status="completed_ok", observed_cost_usd="1.50",
        expected_authority_code_sha256=auth_a,
        billing_status=None,
        billing_evidence=None,
        now_utc=_dt.datetime(2026, 11, 25, 5, 5, 0, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_p3_none["reconciled_cost_usd_exact"] == "1.5"
    assert rec_p3_none["billing_authority_verified"] is False
    assert rec_p3_none["billing_status"] == "hold_unverifiable_post_run_billing"
    assert "billing_verified_post_queried_utc" not in rec_p3_none

    # --- 4. P0-4: Malformed caller scalar ("NaN", None, bad bool) MUST NOT suppress adverse billing_evidence ---
    for case_lbl, bad_cost, bad_disp in (
        ("nan_cost", "NaN", False),
        ("none_cost", None, False),
        ("nonbool_disp", "0.7854", "yes"),
    ):
        vol4 = _SnapVol24(tmp_path / f"p4_{case_lbl}_mnt", tmp_path / f"p4_{case_lbl}_bak")
        gr4 = vol4.mnt / "spend_guard"
        lp4 = gr4 / "account_spend_ledger.json"
        rev4 = execute_spend_authority_op(vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="bootstrap")["ledger_state_sha256"]
        raw_pre4, raw_rates4 = _make_raw_pre_snapshot("14.12")
        t4_0 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
        execute_spend_authority_op(
            vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="reserve",
            attempt_id="att_p04", mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd="14.12", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p04_1234567890",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T02:59:30Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev4,
            billing_pre_raw_summary=raw_pre4, billing_pre_rates=raw_rates4,
            now_utc=t4_0,
        )
        execute_spend_authority_op(
            vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="claim",
            attempt_id="att_p04", mode="preflight", max_allocation_minutes=10,
            ticket_token="tok_p04_1234567890", expected_authority_code_sha256=auth_a,
            modal_app_id="ap-p04", now_utc=t4_0,
        )
        write_volume_terminal_marker(gr4, "att_p04", {
            "attempt_id": "att_p04", "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 300_000_000_000, "pre_commit_container_s": 300.0, "fatal_error": None,
            "modal_app_id": "ap-p04",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        vol4.commit()
        ev4_clean = _make_verified_billing_evidence(lp4, "att_p04", cost_str="0.7854", app_id="ap-p04", guard_root=gr4)
        rec4_init = execute_spend_authority_op(
            vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="reconcile",
            attempt_id="att_p04", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev4_clean,
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 0, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec4_init["billing_status"] == "verified_zero_billed_attributed_credit_only"
        # Submit malformed scalar WITH raw billed_cost="0.01" -> MUST persist & commit hard HOLD before rejecting!
        ev4_paid = _copy.deepcopy(ev4_clean)
        ev4_paid["billing_post"]["raw_summary"]["billed_cost"] = "0.01"
        commits_before = vol4.commits
        with pytest.raises(ReconcileRejectedAfterAdversePersistError):
            execute_spend_authority_op(
                vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="reconcile",
                attempt_id="att_p04", requested_status="completed_ok",
                observed_cost_usd=bad_cost,  # type: ignore[arg-type]
                dispatch_confirmed_not_started=bad_disp,  # type: ignore[arg-type]
                expected_authority_code_sha256=auth_a,
                billing_status="verified_zero_billed_attributed_credit_only",
                billing_evidence=ev4_paid,
                now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
            )
        assert vol4.commits > commits_before
        st4_after = execute_spend_authority_op(vol=vol4, guard_root=gr4, account_ledger=lp4, authority_sha=auth_a, op="status")
        assert st4_after["ledger"]["attempts"]["att_p04"]["billing_status"] == "hold_credit_only_policy_violation"
        assert st4_after["ledger"]["attempts"]["att_p04"]["billing_authority_verified"] is False

    # --- 5. P0-5: Throwing terminate()/kill()/is_alive() retains handle + tmp_dir & tears down all slots ---
    class _ThrowingProcStub:
        def __init__(self, pid: int, *, raise_on: str = "terminate") -> None:
            self.pid = pid
            self._alive = True
            self._raise_on = raise_on
            self.kill_calls = 0

        def start(self) -> None:
            pass

        def is_alive(self) -> bool:
            if self._raise_on == "is_alive":
                raise PermissionError("EPERM on is_alive")
            return self._alive

        def terminate(self) -> None:
            if self._raise_on in ("terminate", "both"):
                raise PermissionError("EPERM on terminate")

        def kill(self) -> None:
            self.kill_calls += 1
            if self._raise_on in ("kill", "both"):
                raise PermissionError("EPERM on kill")

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    class _CleanProcStub:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self._alive = True
            self.terminated = False

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            self.terminated = True
            self._alive = False

        def kill(self) -> None:
            self.terminated = True
            self._alive = False

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    # (5a) Constructor unwind: slot 0 raises PermissionError on terminate+kill; slot 1 fails boot;
    #      slot 0 handle + tmp_dir MUST survive GC, then clean up once slot 0 dies!
    stub_p0 = _ThrowingProcStub(88801, raise_on="both")
    orig_spawn = IsolatedAppWorldPool.__init__
    from gateaudit.appworld_pool import _WorkerSlot
    orig_ws_spawn = _WorkerSlot.spawn
    created_tmp_dirs: List[pathlib.Path] = []
    td_wrefs: List[Any] = []

    def _stub_unwind_spawn(self_slot: Any) -> None:
        if self_slot.slot_id == 0:
            self_slot.proc = stub_p0
            self_slot.pid = stub_p0.pid
            if self_slot._tmp_dir_owner is not None:
                created_tmp_dirs.append(pathlib.Path(self_slot._tmp_dir_owner.name))
                td_wrefs.append(_weakref.ref(self_slot._tmp_dir_owner))
            return
        raise RuntimeError("injected_slot1_boot_failure")

    _WorkerSlot.spawn = _stub_unwind_spawn  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="unconfirmed death.*PermissionError"):
            IsolatedAppWorldPool(num_workers=2, backend="local_sqlite")
    finally:
        _WorkerSlot.spawn = orig_ws_spawn  # type: ignore[assignment]

    _gc.collect()
    assert len(created_tmp_dirs) == 1 and created_tmp_dirs[0].is_dir()
    assert td_wrefs[0]() is not None
    surv_now = get_unterminated_worker_slots()
    assert any(s.proc is stub_p0 for s in surv_now)
    # Confirm death -> pruning cleans up tmp_dir cleanly!
    stub_p0._alive = False
    stub_p0._raise_on = "none"
    surv_after = get_unterminated_worker_slots()
    assert not any(s.proc is stub_p0 for s in surv_after)
    assert not created_tmp_dirs[0].exists()

    # (5b) pool.close() with 2 slots: slot 0 throws PermissionError on terminate+kill, slot 1 is a normal stub
    #      -> slot 1 MUST STILL be torn down, slot 0 + tmp_dir retained across GC, then cleaned on death!
    stub_c0 = _ThrowingProcStub(88802, raise_on="both")
    stub_c1 = _CleanProcStub(88803)
    pool_c = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
    pool_c_tmp = pathlib.Path(pool_c._tmp_dir.name)  # type: ignore[union-attr]
    # Replace slots cleanly after shutting down the real worker
    assert pool_c._slots[0].shutdown() is True
    s_fake0 = _WorkerSlot(0, pool_c._ctx, "local_sqlite", pool_c.fixture_root, pool_c.work_root, None, auto_spawn=False, tmp_dir_owner=pool_c._tmp_dir)
    s_fake0.proc = stub_c0
    s_fake0.pid = stub_c0.pid
    s_fake1 = _WorkerSlot(1, pool_c._ctx, "local_sqlite", pool_c.fixture_root, pool_c.work_root, None, auto_spawn=False, tmp_dir_owner=pool_c._tmp_dir)
    s_fake1.proc = stub_c1
    s_fake1.pid = stub_c1.pid
    pool_c._slots = [s_fake0, s_fake1]
    with pytest.raises(RuntimeError, match="could not confirm worker death on slot\\(s\\) \\[0\\].*PermissionError"):
        pool_c.close()
    assert stub_c1.terminated is True and stub_c1.is_alive() is False
    del pool_c
    _gc.collect()
    assert pool_c_tmp.is_dir()
    assert any(s.proc is stub_c0 for s in get_unterminated_worker_slots())
    stub_c0._alive = False
    stub_c0._raise_on = "none"
    assert not any(s.proc is stub_c0 for s in get_unterminated_worker_slots())
    assert not pool_c_tmp.exists()

    # --- 6. Dim 3: End-to-end failure telemetry on independent timeout & forked non-lead (C3) summarizer ---
    t_dim3 = make_synthetic_appworld_split("dev")[0]
    tok_d3 = MockTestTokenizer()
    h_c0 = HarnessConfig(
        name="C0_full_history", strategy="full_history", max_steps=5, max_context_tokens=4096, max_generation_tokens=16
    )
    h_c3 = HarnessConfig(
        name="C3_working_memory", strategy="working_memory", max_steps=5, max_context_tokens=4096,
        max_generation_tokens=16, compaction_trigger_tokens=50, compaction_keep_recent=1,
    )
    release_hang = _th.Event()

    class _HangingSGLangStub(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_d3)
            self._call_n = 0

        def generate_from_token_ids(
            self, token_ids: Tuple[int, ...], rendered_text: str, *args: Any, **kwargs: Any
        ) -> LLMResponse:
            self._call_n += 1
            release_hang.wait(timeout=2.0)
            return LLMResponse(
                assistant_text="```python\nprint('ok')\n```",
                action_code="print('ok')",
                prompt_tokens=len(token_ids),
                completion_tokens=4,
                kv_cached_tokens=0,
                simulated_or_wall_ms=1.0,
                completion_token_ids=(1, 2, 3, 4),
            )

    # (6a) Independent cohort timeout preserves frozen cell snapshot on propagated exception!
    stub_ind = _HangingSGLangStub()
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=3.0) as pool_ind:
        with pytest.raises(RuntimeError) as exc_ind_info:
            run_parallel_independent_cohort(
                pool=pool_ind, tasks=[t_dim3], harnesses=[h_c0, h_c3], tokenizer=tok_d3, llm=stub_ind,
                experiment_prefix="d3_ind", step_timeout_s=0.15, task_timeout_s=0.30,
            )
        release_hang.set()
        pool_ind.drain_outstanding_callbacks(2.0)
    ind_snap = getattr(exc_ind_info.value, "telemetry_snapshot", None)
    assert isinstance(ind_snap, dict)
    assert ind_snap["llm_calls_issued"] == 1
    assert ind_snap["llm_calls_completed"] == 0
    assert ind_snap["llm_calls_failed"] == 0
    assert ind_snap["llm_calls_outstanding"] == 1
    assert ind_snap["prompt_tokens_total"] is None
    assert ind_snap["has_unknown_llm_usage"] is True
    assert hasattr(exc_ind_info.value, "failed_cell_telemetry")

    # (6b) Forked cohort [C0, C3] with failing C3 summarizer preserves C3 summarizer usage on BOTH exception & timeout!
    for sum_mode in ("raise", "timeout"):
        sum_release = _th.Event()

        class _C3SumFaultSGLangStub(SGLangHTTPClient):
            def __init__(self, mode: str) -> None:
                super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_d3)
                self._mode = mode

            def generate_raw_from_token_ids(
                self, token_ids: Tuple[int, ...], *args: Any, **kwargs: Any
            ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
                if self._mode == "raise":
                    raise RuntimeError("injected_c3_summarizer_fault")
                sum_release.wait(timeout=2.0)
                return ("summary", len(token_ids), 4, 0, (1, 2, 3, 4), 1.0)

            def generate_from_token_ids(
                self, token_ids: Tuple[int, ...], rendered_text: str, *args: Any, **kwargs: Any
            ) -> LLMResponse:
                return LLMResponse(
                    assistant_text="```python\nprint('" + ("x" * 60) + "')\n```",
                    action_code="print('" + ("x" * 60) + "')",
                    prompt_tokens=len(token_ids),
                    completion_tokens=4,
                    kv_cached_tokens=0,
                    simulated_or_wall_ms=1.0,
                    completion_token_ids=(1, 2, 3, 4),
                )

        stub_fk = _C3SumFaultSGLangStub(sum_mode)
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=3.0) as pool_fk:
            with pytest.raises(RuntimeError) as exc_fk_info:
                run_parallel_forked_cohort(
                    pool=pool_fk, tasks=[t_dim3], harnesses=[h_c0, h_c3], tokenizer=tok_d3, llm=stub_fk,
                    experiment_prefix=f"d3_fk_{sum_mode}",
                    step_timeout_s=(0.25 if sum_mode == "timeout" else 5.0),
                    task_timeout_s=(1.0 if sum_mode == "timeout" else 10.0),
                )
            sum_release.set()
            pool_fk.drain_outstanding_callbacks(2.0)
        fk_snap = getattr(exc_fk_info.value, "telemetry_snapshot", None)
        assert isinstance(fk_snap, dict), f"missing telemetry_snapshot in {sum_mode}"
        assert fk_snap["summarizer_calls_issued"] >= 1, (sum_mode, fk_snap)
        assert fk_snap["has_unknown_summarizer_usage"] is True, (sum_mode, fk_snap)
        assert "C3_working_memory" in fk_snap.get("per_harness_summarizer_telemetry", {}), (sum_mode, fk_snap)
        assert fk_snap["per_harness_summarizer_telemetry"]["C3_working_memory"]["has_unknown_usage"] is True


def test_s2_r25_regressions_clearance_window_clock_isolation_teardown_and_concurrent_telemetry(
    tmp_path: pathlib.Path,
) -> None:
    """
    S2-R25 blind-audit regression suite:
      1. P0-1: Old or lower-amount billing report CANNOT re-clear invalidated/escalated exposure;
               fresh newer report reconciling the escalated exposure re-clears cleanly.
      2. P0-2: (a) Invalid run_started_utc + valid run_finished_utc=04:00:01Z retains 04:00:01Z on HOLD;
               (b) Tampered durable marker terminal_utc or modal_app_id fails recovery on verified row;
               (c) Authority clock 03:59:59Z rejects future/unclosed post_started_utc=04:00:05Z.
      3. P0-3: Malformed ancillary data (metered_cost='1e309' OverflowError, note=float('nan')) NEVER
               blocks persisting and committing independently established paid-billing HOLD.
      4. P1:   Tighter persisted caller_budget_cap_usd=1.00 sets cumulative_budget_exceeded=True and
               upgrades to hold_cumulative_budget_ceiling_exceeded on $1.25 replay.
      5. P0-4: Shared TemporaryDirectory is NOT deleted when slot A dies before registering still-live
               slot B (both direct 2-slot registration and multi-slot pool.close() teardown batch).
      6. P0-5: (a) Two concurrent forked branches (A raises transport error after B issues a request;
                   B times out with callback_still_running=True) preserve BOTH A and B in
                   err.failed_branch_telemetry;
               (b) Independent C3 cell completing 1 summarization before a later main-call exception
                   preserves known completed summarizer token totals separately from unknown main usage.
    """
    import copy as _copy
    import datetime as _dt
    from decimal import Decimal
    import gc as _gc
    import json as _json
    import shutil as _shutil
    import tempfile as _tempfile
    import threading as _th
    import time as _time
    from gateaudit.appworld_pool import (
        IsolatedAppWorldPool,
        _WorkerSlot,
        _register_unterminated_worker_slot,
        get_unterminated_worker_slots,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig
    from gateaudit.live_sglang import (
        SGLangHTTPClient,
        make_live_sglang_summarizer,
        run_parallel_forked_cohort,
        run_single_live_cell,
    )
    from gateaudit.spend_guard import (
        ReconcileRejectedAfterAdversePersistError,
        execute_spend_authority_op,
        write_volume_terminal_marker,
    )

    auth_a = "e" * 64

    class _SnapVol25:
        def __init__(self, mnt: pathlib.Path, backing: pathlib.Path) -> None:
            self.mnt = mnt
            self.backing = backing
            self.commits = 0
            self.mnt.mkdir(parents=True, exist_ok=True)
            self.backing.mkdir(parents=True, exist_ok=True)

        def reload(self) -> None:
            for item in list(self.mnt.iterdir()):
                if item.is_dir():
                    _shutil.rmtree(item)
                else:
                    item.unlink()
            for item in self.backing.iterdir():
                dst = self.mnt / item.name
                if item.is_dir():
                    _shutil.copytree(item, dst)
                else:
                    _shutil.copy2(item, dst)

        def commit(self) -> None:
            self.commits += 1
            for item in list(self.backing.iterdir()):
                if item.is_dir():
                    _shutil.rmtree(item)
                else:
                    item.unlink()
            for item in self.mnt.iterdir():
                dst = self.backing / item.name
                if item.is_dir():
                    _shutil.copytree(item, dst)
                else:
                    _shutil.copy2(item, dst)

    def _setup_claimed_preflight(
        sub: str,
        *,
        attempt_id: str,
        app_id: str,
        caller_cap: float = 11.50,
        alloc_start: str = "2026-11-25T03:55:00Z",
        terminal_utc: str = "2026-11-25T03:59:59Z",
    ) -> Tuple[_SnapVol25, pathlib.Path, pathlib.Path]:
        vol = _SnapVol25(tmp_path / f"{sub}_mnt", tmp_path / f"{sub}_bak")
        gr = vol.mnt / "spend_guard"
        lp = gr / "account_spend_ledger.json"
        rev = execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="bootstrap"
        )["ledger_state_sha256"]
        raw_pre, raw_rates = _make_raw_pre_snapshot("14.12")
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="reserve",
            attempt_id=attempt_id, mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd="14.12", caller_budget_cap_usd=caller_cap,
            observed_all_in_rate_usd_hr="4.7124", ticket_token=f"tok_{attempt_id}_12345",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T03:54:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev,
            billing_pre_raw_summary=raw_pre, billing_pre_rates=raw_rates,
            now_utc=_dt.datetime(2026, 11, 25, 3, 54, 30, tzinfo=_dt.timezone.utc),
        )
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="claim",
            attempt_id=attempt_id, mode="preflight", max_allocation_minutes=10,
            ticket_token=f"tok_{attempt_id}_12345", expected_authority_code_sha256=auth_a,
            modal_app_id=app_id, now_utc=_dt.datetime(2026, 11, 25, 3, 55, 0, tzinfo=_dt.timezone.utc),
        )
        write_volume_terminal_marker(gr, attempt_id, {
            "attempt_id": attempt_id, "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": alloc_start, "terminal_utc": terminal_utc,
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 299_000_000_000, "pre_commit_container_s": 299.0, "fatal_error": None,
            "modal_app_id": app_id,
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        vol.commit()
        return vol, gr, lp

    def _make_03_ev(
        lp: pathlib.Path,
        gr: pathlib.Path,
        attempt_id: str,
        app_id: str,
        *,
        cost_str: str = "0.7854",
        post_start: str = "2026-11-25T04:01:00Z",
        post_end: str = "2026-11-25T04:01:02Z",
    ) -> Dict[str, Any]:
        ev = _make_verified_billing_evidence(lp, attempt_id, cost_str=cost_str, app_id=app_id, guard_root=gr)
        ev["run_started_utc"] = "2026-11-25T03:54:50Z"
        ev["run_finished_utc"] = "2026-11-25T03:59:59Z"
        ev["resource_window_started_utc"] = "2026-11-25T03:55:00Z"
        ev["resource_window_finished_utc"] = "2026-11-25T03:59:59Z"
        ev["billing_post"]["queried_started_utc"] = post_start
        ev["billing_post"]["queried_utc"] = post_end
        c_h100 = str(Decimal(cost_str) - Decimal("0.0200"))
        ev["billing_report_rows"] = [
            {"object_id": app_id, "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": c_h100},
            {"object_id": app_id, "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.0100"},
            {"object_id": app_id, "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.0100"},
        ]
        return ev

    # --- 1. P0-1: Old or lower-amount billing report CANNOT re-clear invalidated $1.25 escalation ---
    vol1, gr1, lp1 = _setup_claimed_preflight("p01", attempt_id="att_r25_p1", app_id="ap-r25-p1")
    ev1_orig = _make_03_ev(lp1, gr1, "att_r25_p1", "ap-r25-p1", cost_str="0.7854")
    rec1_init = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
        attempt_id="att_r25_p1", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev1_orig,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec1_init["billing_authority_verified"] is True

    # Evidence-free escalation to $1.25 invalidates clearance and records invalidation fence + required exposure!
    rec1_esc = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
        attempt_id="att_r25_p1", requested_status="completed_ok", observed_cost_usd="1.25",
        expected_authority_code_sha256=auth_a,
        now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec1_esc["reconciled_cost_usd"] == 1.25
    assert rec1_esc["billing_authority_verified"] is False
    assert rec1_esc["billing_status"] == "hold_unverifiable_post_run_billing"
    assert rec1_esc["billing_clearance_min_post_queried_utc"] == "2026-11-25T04:01:00Z"
    assert rec1_esc["billing_required_verified_exposure_exact"] == "1.25"

    # (1a) Resubmitting the IDENTICAL old $0.7854 report MUST FAIL to re-clear!
    with pytest.raises(RuntimeError, match="strictly newer|does not reconcile|without authority-verified"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="att_r25_p1", requested_status="completed_ok", observed_cost_usd="1.25",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=_copy.deepcopy(ev1_orig),
            now_utc=_dt.datetime(2026, 11, 25, 4, 3, 0, tzinfo=_dt.timezone.utc),
        )
    st1_a = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    assert st1_a["ledger"]["attempts"]["att_r25_p1"]["billing_authority_verified"] is False

    # (1b) Resubmitting a NEWER $0.7854 report (still below $1.25) MUST ALSO FAIL to re-clear!
    ev1_newer_low = _make_03_ev(
        lp1, gr1, "att_r25_p1", "ap-r25-p1", cost_str="0.7854",
        post_start="2026-11-25T04:04:00Z", post_end="2026-11-25T04:04:02Z",
    )
    with pytest.raises(RuntimeError, match="does not reconcile|without authority-verified"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="att_r25_p1", requested_status="completed_ok", observed_cost_usd="1.25",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev1_newer_low,
            now_utc=_dt.datetime(2026, 11, 25, 4, 4, 5, tzinfo=_dt.timezone.utc),
        )
    st1_b = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    assert st1_b["ledger"]["attempts"]["att_r25_p1"]["billing_authority_verified"] is False

    # (1c) Fresh newer report attributing $1.25 reconciles the exposure and re-clears cleanly!
    ev1_fresh_125 = _make_03_ev(
        lp1, gr1, "att_r25_p1", "ap-r25-p1", cost_str="1.2500",
        post_start="2026-11-25T04:05:00Z", post_end="2026-11-25T04:05:02Z",
    )
    rec1_ok = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
        attempt_id="att_r25_p1", requested_status="completed_ok", observed_cost_usd="1.25",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev1_fresh_125,
        now_utc=_dt.datetime(2026, 11, 25, 4, 5, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec1_ok["billing_authority_verified"] is True
    assert rec1_ok["billing_verified_post_queried_utc"] == "2026-11-25T04:05:00Z"
    assert "billing_required_verified_exposure_exact" not in rec1_ok

    # --- 2. P0-2: (a) Invalid run_started_utc still retains valid run_finished_utc=04:00:01Z on HOLD ---
    vol2a, gr2a, lp2a = _setup_claimed_preflight("p02a", attempt_id="att_r25_p2a", app_id="ap-r25-p2a")
    ev2a_bad_start = _make_03_ev(lp2a, gr2a, "att_r25_p2a", "ap-r25-p2a")
    ev2a_bad_start["run_started_utc"] = "NOT-A-VALID-TIMESTAMP"
    ev2a_bad_start["run_finished_utc"] = "2026-11-25T04:00:01Z"
    rec2a_hold = execute_spend_authority_op(
        vol=vol2a, guard_root=gr2a, account_ledger=lp2a, authority_sha=auth_a, op="reconcile",
        attempt_id="att_r25_p2a", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="hold_unverifiable_post_run_billing",
        billing_evidence=ev2a_bad_start,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec2a_hold["billing_status"] == "hold_unverifiable_post_run_billing"
    assert rec2a_hold["billing_window_end_utc"] == "2026-11-25T04:00:01Z"
    # Corrected replay using only 03:00Z rows while 04:00Z is open MUST REFUSE!
    ev2a_03_only = _make_03_ev(lp2a, gr2a, "att_r25_p2a", "ap-r25-p2a")
    with pytest.raises(RuntimeError, match="shrinks previously observed|precedes closed UTC hour|without authority-verified"):
        execute_spend_authority_op(
            vol=vol2a, guard_root=gr2a, account_ledger=lp2a, authority_sha=auth_a, op="reconcile",
            attempt_id="att_r25_p2a", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev2a_03_only,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
        )

    # --- 2b. P0-2: Durable marker end expansion or modal_app_id mismatch fails closed on verified row ---
    vol2b, gr2b, lp2b = _setup_claimed_preflight("p02b", attempt_id="att_r25_p2b", app_id="ap-r25-p2b")
    ev2b_ok = _make_03_ev(lp2b, gr2b, "att_r25_p2b", "ap-r25-p2b")
    rec2b_ok = execute_spend_authority_op(
        vol=vol2b, guard_root=gr2b, account_ledger=lp2b, authority_sha=auth_a, op="reconcile",
        attempt_id="att_r25_p2b", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev2b_ok,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec2b_ok["billing_authority_verified"] is True
    # Edit durable marker terminal_utc from 03:59:59Z -> 04:00:01Z: recovery AND evidence-free replay MUST FAIL!
    tm2b_path = vol2b.backing / "spend_guard" / "terminal" / "att_r25_p2b.json"
    tm2b_orig = _json.loads(tm2b_path.read_text(encoding="utf-8"))
    tm2b_expanded = dict(tm2b_orig)
    tm2b_expanded["terminal_utc"] = "2026-11-25T04:00:01Z"
    tm2b_path.write_text(_json.dumps(tm2b_expanded), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT.*(?:terminal_utc|window end)"):
        execute_spend_authority_op(
            vol=vol2b, guard_root=gr2b, account_ledger=lp2b, authority_sha=auth_a, op="reconcile",
            attempt_id="att_r25_p2b", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
        )
    # Also verify tampering durable marker modal_app_id fails closed on recovery!
    tm2b_bad_aid = dict(tm2b_orig)
    tm2b_bad_aid["modal_app_id"] = "ap-different-id"
    tm2b_path.write_text(_json.dumps(tm2b_bad_aid), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT.*billing_attributed_app_id"):
        execute_spend_authority_op(
            vol=vol2b, guard_root=gr2b, account_ledger=lp2b, authority_sha=auth_a, op="status"
        )

    # --- 2c. P0-2: Authority clock 03:59:59Z rejects future/unclosed post_started_utc=04:00:05Z ---
    vol2c, gr2c, lp2c = _setup_claimed_preflight("p02c", attempt_id="att_r25_p2c", app_id="ap-r25-p2c")
    ev2c_future = _make_03_ev(
        lp2c, gr2c, "att_r25_p2c", "ap-r25-p2c",
        post_start="2026-11-25T04:00:05Z", post_end="2026-11-25T04:00:06Z",
    )
    with pytest.raises(RuntimeError, match="precedes closed UTC hour|in the future relative to authority time"):
        execute_spend_authority_op(
            vol=vol2c, guard_root=gr2c, account_ledger=lp2c, authority_sha=auth_a, op="reconcile",
            attempt_id="att_r25_p2c", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev2c_future,
            now_utc=_dt.datetime(2026, 11, 25, 3, 59, 59, tzinfo=_dt.timezone.utc),
        )
    st2c = execute_spend_authority_op(vol=vol2c, guard_root=gr2c, account_ledger=lp2c, authority_sha=auth_a, op="status")
    assert st2c["ledger"]["attempts"]["att_r25_p2c"]["billing_status"] != "verified_zero_billed_attributed_credit_only"

    # --- 3. P0-3: metered_cost='1e309' OverflowError & note=float('nan') NEVER block paid-billing HOLD ---
    for p3_case in ("overflow_metered", "nan_note"):
        vol3, gr3, lp3 = _setup_claimed_preflight(f"p03_{p3_case}", attempt_id=f"att_{p3_case}", app_id=f"ap-{p3_case}")
        ev3_ok = _make_03_ev(lp3, gr3, f"att_{p3_case}", f"ap-{p3_case}")
        rec3_init = execute_spend_authority_op(
            vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="reconcile",
            attempt_id=f"att_{p3_case}", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev3_ok,
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec3_init["billing_authority_verified"] is True

        ev3_paid = _copy.deepcopy(ev3_ok)
        ev3_paid["billing_post"]["raw_summary"]["billed_cost"] = "0.01"
        note_arg: Any = ""
        if p3_case == "overflow_metered":
            ev3_paid["billing_post"]["raw_summary"]["metered_cost"] = "1e309"
        else:
            note_arg = float("nan")
        commits_before = vol3.commits
        with pytest.raises(ReconcileRejectedAfterAdversePersistError):
            execute_spend_authority_op(
                vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="reconcile",
                attempt_id=f"att_{p3_case}", requested_status="completed_ok", observed_cost_usd="0.7854",
                note=note_arg,
                expected_authority_code_sha256=auth_a,
                billing_status="verified_zero_billed_attributed_credit_only",
                billing_evidence=ev3_paid,
                now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
            )
        assert vol3.commits > commits_before
        st3_after = execute_spend_authority_op(vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="status")
        assert st3_after["ledger"]["attempts"][f"att_{p3_case}"]["billing_status"] == "hold_credit_only_policy_violation"
        assert st3_after["ledger"]["attempts"][f"att_{p3_case}"]["billing_authority_verified"] is False

    # --- 4. P1: Persisted tighter caller_budget_cap_usd=1.00 triggers cumulative_budget_exceeded=True ---
    vol_cap, gr_cap, lp_cap = _setup_claimed_preflight(
        "p1_cap", attempt_id="att_r25_cap", app_id="ap-r25-cap", caller_cap=1.00
    )
    ev_cap_ok = _make_03_ev(lp_cap, gr_cap, "att_r25_cap", "ap-r25-cap")
    rec_cap_init = execute_spend_authority_op(
        vol=vol_cap, guard_root=gr_cap, account_ledger=lp_cap, authority_sha=auth_a, op="reconcile",
        attempt_id="att_r25_cap", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_cap_ok,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_cap_init["cumulative_budget_exceeded"] is False
    rec_cap_over = execute_spend_authority_op(
        vol=vol_cap, guard_root=gr_cap, account_ledger=lp_cap, authority_sha=auth_a, op="reconcile",
        attempt_id="att_r25_cap", requested_status="completed_ok", observed_cost_usd="1.25",
        expected_authority_code_sha256=auth_a,
        now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_cap_over["cumulative_budget_exceeded"] is True
    assert rec_cap_over["billing_status"] == "hold_cumulative_budget_ceiling_exceeded"
    assert rec_cap_over["billing_authority_verified"] is False

    # --- 5. P0-4: Shared TemporaryDirectory survives A's death when registering still-live B ---
    class _ManualProcStub:
        def __init__(self, pid: int, *, killable: bool = False) -> None:
            self.pid = pid
            self._alive = True
            self._killable = killable

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            if self._killable:
                self._alive = False

        def kill(self) -> None:
            if self._killable:
                self._alive = False

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    # (5a) Direct 2-slot shared-directory registration: A registered & dies, then live B registered -> dir survives!
    for b_cleanup_flag in (True, False):
        td_shared = _tempfile.TemporaryDirectory(prefix="gateaudit_r25_p04_")
        td_path = pathlib.Path(td_shared.name)
        assert td_path.is_dir()
        import multiprocessing as _mp
        ctx_mp = _mp.get_context("spawn")
        slot_a = _WorkerSlot(0, ctx_mp, "local_sqlite", tmp_path, td_path, None, auto_spawn=False, tmp_dir_owner=td_shared)
        slot_b = _WorkerSlot(1, ctx_mp, "local_sqlite", tmp_path, td_path, None, auto_spawn=False, tmp_dir_owner=td_shared)
        proc_a = _ManualProcStub(99101)
        proc_b = _ManualProcStub(99102)
        slot_a.proc, slot_a.pid = proc_a, proc_a.pid
        slot_b.proc, slot_b.pid = proc_b, proc_b.pid

        _register_unterminated_worker_slot(slot_a, tmp_dir=td_shared, cleanup_on_prune=True)
        proc_a._alive = False  # A dies BEFORE B is registered!
        _register_unterminated_worker_slot(slot_b, tmp_dir=td_shared, cleanup_on_prune=b_cleanup_flag)
        assert td_path.is_dir(), f"shared tmp_dir deleted while slot B still alive (cleanup_flag={b_cleanup_flag})"
        assert any(s is slot_b for s in get_unterminated_worker_slots())
        assert not any(s is slot_a for s in get_unterminated_worker_slots())
        # Confirm B dead -> shared tmp_dir now cleans up cleanly!
        proc_b._alive = False
        assert not any(s is slot_b for s in get_unterminated_worker_slots())
        assert not td_path.exists(), f"shared tmp_dir failed to clean up after B died (cleanup_flag={b_cleanup_flag})"

    # (5b) Multi-slot pool.close(): slot 0 dies during teardown while slot 1 survives -> dir survives across GC!
    pool_p4 = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
    pool_p4_dir = pathlib.Path(pool_p4._tmp_dir.name)  # type: ignore[union-attr]
    assert pool_p4._slots[0].shutdown() is True
    p4_a = _ManualProcStub(99201, killable=True)
    p4_b = _ManualProcStub(99202, killable=False)
    s4_a = _WorkerSlot(0, pool_p4._ctx, "local_sqlite", pool_p4.fixture_root, pool_p4.work_root, None, auto_spawn=False, tmp_dir_owner=pool_p4._tmp_dir)
    s4_b = _WorkerSlot(1, pool_p4._ctx, "local_sqlite", pool_p4.fixture_root, pool_p4.work_root, None, auto_spawn=False, tmp_dir_owner=pool_p4._tmp_dir)
    s4_a.proc, s4_a.pid = p4_a, p4_a.pid
    s4_b.proc, s4_b.pid = p4_b, p4_b.pid
    # Simulate s4_a already registered earlier (e.g. from prior respawn failure), then dying during close while s4_b survives!
    _register_unterminated_worker_slot(s4_a, tmp_dir=pool_p4._tmp_dir, cleanup_on_prune=True)
    pool_p4._slots = [s4_a, s4_b]
    with pytest.raises(RuntimeError, match="could not confirm worker death on slot\\(s\\) \\[1\\]"):
        pool_p4.close()
    del pool_p4
    _gc.collect()
    assert pool_p4_dir.is_dir(), "pool_p4 tmp_dir was prematurely deleted while slot 1 survived"
    assert any(s.proc is p4_b for s in get_unterminated_worker_slots())
    p4_b._alive = False
    assert not any(s.proc is p4_b for s in get_unterminated_worker_slots())
    assert not pool_p4_dir.exists()

    # --- 6. P0-5: (a) Concurrent forked sibling failure retains BOTH A (exception) and B (timeout) ---
    tasks_p5 = make_synthetic_appworld_split("dev")[:2]
    tid_a, tid_b = tasks_p5[0].task_id, tasks_p5[1].task_id
    tok_p5 = MockTestTokenizer()
    h_p5 = HarnessConfig(
        name="C0_full_history", strategy="full_history", max_steps=5, max_context_tokens=4096, max_generation_tokens=16
    )
    h_p5_b = HarnessConfig(
        name="C1_sliding_window", strategy="sliding_window", max_steps=5, max_context_tokens=4096,
        max_generation_tokens=16, window_turns=4,
    )
    b_issued_ev = _th.Event()
    b_release_ev = _th.Event()

    class _ConcurrentSiblingSGLangStub(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_p5)

        def generate_from_token_ids(
            self,
            token_ids: Tuple[int, ...],
            rendered_text: str,
            *args: Any,
            task_id: str = "",
            **kwargs: Any,
        ) -> LLMResponse:
            if task_id == tid_b:
                b_issued_ev.set()
                b_release_ev.wait(timeout=2.5)
                return LLMResponse(
                    assistant_text="```python\nprint('b')\n```",
                    action_code="print('b')",
                    prompt_tokens=len(token_ids),
                    completion_tokens=4,
                    kv_cached_tokens=0,
                    simulated_or_wall_ms=1.0,
                    completion_token_ids=(1, 2, 3, 4),
                )
            # Branch A waits until B has issued its request, then raises transport error!
            b_issued_ev.wait(timeout=2.0)
            raise ConnectionError("injected_branch_a_transport_error")

    stub_sib = _ConcurrentSiblingSGLangStub()
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=3.0) as pool_sib:
        with pytest.raises(ConnectionError) as exc_sib_info:
            run_parallel_forked_cohort(
                pool=pool_sib,
                tasks=[tasks_p5[0], tasks_p5[1]],
                harnesses=[h_p5, h_p5_b],
                tokenizer=tok_p5,
                llm=stub_sib,
                experiment_prefix="r25_p05_sib",
                step_timeout_s=0.20,
                task_timeout_s=0.45,
            )
        b_release_ev.set()
        pool_sib.drain_outstanding_callbacks(2.0)

    failed_snaps = getattr(exc_sib_info.value, "failed_branch_telemetry", ())
    assert isinstance(failed_snaps, tuple) and len(failed_snaps) == 2, f"Expected both A & B snapshots, got {failed_snaps!r}"
    snaps_by_tid = {sn["task_id"]: sn for sn in failed_snaps}
    assert set(snaps_by_tid.keys()) == {tid_a, tid_b}, snaps_by_tid
    assert snaps_by_tid[tid_a]["status"] == "exception"
    assert snaps_by_tid[tid_a]["llm_calls_issued"] == 1
    assert snaps_by_tid[tid_a]["llm_calls_failed"] == 1
    assert snaps_by_tid[tid_b]["llm_calls_issued"] == 1
    assert snaps_by_tid[tid_b]["llm_calls_outstanding"] == 1
    assert snaps_by_tid[tid_b]["callback_still_running"] is True
    assert snaps_by_tid[tid_b]["has_unknown_llm_usage"] is True
    assert snaps_by_tid[tid_b]["prompt_tokens_total"] is None
    assert snaps_by_tid[tid_b].get("aborted_by_sibling") is True

    # --- 6b. P0-5: Independent C3 cell completing 1 summarization before main-call exception retains token totals ---
    h_c3_p5 = HarnessConfig(
        name="C3_working_memory", strategy="working_memory", max_steps=5, max_context_tokens=4096,
        max_generation_tokens=16, compaction_trigger_tokens=50, compaction_keep_recent=1,
    )

    class _C3SumThenMainFailStub(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_p5)
            self._main_calls = 0

        def generate_raw_from_token_ids(
            self, token_ids: Tuple[int, ...], *args: Any, **kwargs: Any
        ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
            summary_txt = "Summary of earlier turns."
            c_ids = tuple(tok_p5.encode_text(summary_txt))
            return (summary_txt, len(token_ids), len(c_ids), 0, c_ids, 2.5)

        def generate_from_token_ids(
            self, token_ids: Tuple[int, ...], rendered_text: str, *args: Any, **kwargs: Any
        ) -> LLMResponse:
            self._main_calls += 1
            if self._main_calls >= 3:
                raise ConnectionError("injected_post_summary_main_fault")
            return LLMResponse(
                assistant_text="```python\nprint('" + ("z" * 60) + "')\n```",
                action_code="print('" + ("z" * 60) + "')",
                prompt_tokens=len(token_ids),
                completion_tokens=4,
                kv_cached_tokens=0,
                simulated_or_wall_ms=1.0,
                completion_token_ids=(1, 2, 3, 4),
            )

    stub_c3 = _C3SumThenMainFailStub()
    sum_fn_c3 = make_live_sglang_summarizer(stub_c3, tok_p5, decode_seed=h_c3_p5.decode_seed)
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=3.0) as pool_c3:
        with pytest.raises(ConnectionError) as exc_c3_info:
            run_single_live_cell(
                pool=pool_c3,
                slot_index=0,
                task=tasks_p5[0],
                harness=h_c3_p5,
                tokenizer=tok_p5,
                llm=stub_c3,
                summarizer=sum_fn_c3,
                experiment_prefix="r25_p05_c3",
                step_timeout_s=5.0,
                task_timeout_s=10.0,
            )
    c3_snap = getattr(exc_c3_info.value, "telemetry_snapshot", None)
    assert isinstance(c3_snap, dict)
    assert c3_snap["status"] == "exception"
    assert c3_snap["has_unknown_llm_usage"] is True
    assert c3_snap["prompt_tokens_total"] is None
    assert c3_snap["summarizer_calls_issued"] >= 1
    assert c3_snap["summarizer_calls_completed"] == c3_snap["summarizer_calls_issued"]
    assert c3_snap["has_unknown_summarizer_usage"] is False
    assert isinstance(c3_snap["summarizer_prompt_tokens"], int) and c3_snap["summarizer_prompt_tokens"] > 0
    assert isinstance(c3_snap["summarizer_completion_tokens"], int) and c3_snap["summarizer_completion_tokens"] > 0
    assert c3_snap["completed_summarizer_prompt_tokens"] == c3_snap["summarizer_prompt_tokens"]
    assert c3_snap["completed_summarizer_completion_tokens"] == c3_snap["summarizer_completion_tokens"]
    assert isinstance(c3_snap["summarizer_wall_ms"], float) and c3_snap["summarizer_wall_ms"] >= 2.5


def test_s2_r26_regressions_single_tx_clearance_clock_resampling_claim_window_interrupt_teardown_and_atomic_fork_handoff(
    tmp_path: pathlib.Path,
) -> None:
    """
    S2-R26 blind-audit regression suite:
      1. P0-1: Submitting observed_cost_usd="1.25" TOGETHER WITH the same old $0.7854 (04:01Z) report
               in ONE request MUST NOT retain verified clearance; persists $1.25 on HOLD, blocks next
               admission, and re-clears ONLY with a strictly newer report attributing >= $1.25.
      2. P0-2: Clock advancing past ticket expiry between pre-lock validation and post-ledger-load lock
               check MUST fail BOTH check_claim_admissible and claim; when still valid, claim records
               the post-load authority clock in claimed_utc.
      3. P0-3: Recovery binds exact ledger/claim claimed_utc equality AND earliest-start/latest-end
               durable window containment (editing claim claimed_utc to 02:59:59Z fails recovery).
      4. P0-4: KeyboardInterrupt during slot 0 shutdown (on initial close(), already_closed retry, and
               __init__ unwind) AND ValueError reading proc.pid from a closed handle STILL retain every
               unconfirmed/unvisited sibling and its shared TemporaryDirectory across GC until death.
      5. P1/Dim 3: Atomic fork handoff under tel_lock NEVER double-counts a completed C3 summary across
                   parent and child failure/timeout snapshots.
    """
    import copy as _copy
    import datetime as _dt
    from decimal import Decimal
    import gc as _gc
    import json as _json
    import shutil as _shutil
    import threading as _th
    import time as _time
    import gateaudit.spend_guard as _sg
    from gateaudit.appworld_pool import (
        IsolatedAppWorldPool,
        _WorkerSlot,
        get_unterminated_worker_slots,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig
    from gateaudit.live_sglang import SGLangHTTPClient, run_parallel_forked_cohort
    from gateaudit.spend_guard import (
        ReconcileRejectedAfterAdversePersistError,
        execute_spend_authority_op,
        write_volume_terminal_marker,
    )

    auth_a = "f" * 64

    class _SnapVol26:
        def __init__(self, mnt: pathlib.Path, backing: pathlib.Path) -> None:
            self.mnt = mnt
            self.backing = backing
            self.commits = 0
            self.mnt.mkdir(parents=True, exist_ok=True)
            self.backing.mkdir(parents=True, exist_ok=True)

        def reload(self) -> None:
            for item in list(self.mnt.iterdir()):
                if item.is_dir():
                    _shutil.rmtree(item)
                else:
                    item.unlink()
            for item in self.backing.iterdir():
                dst = self.mnt / item.name
                if item.is_dir():
                    _shutil.copytree(item, dst)
                else:
                    _shutil.copy2(item, dst)

        def commit(self) -> None:
            self.commits += 1
            for item in list(self.backing.iterdir()):
                if item.is_dir():
                    _shutil.rmtree(item)
                else:
                    item.unlink()
            for item in self.mnt.iterdir():
                dst = self.backing / item.name
                if item.is_dir():
                    _shutil.copytree(item, dst)
                else:
                    _shutil.copy2(item, dst)

    def _setup_preflight(sub: str, attempt_id: str, app_id: str) -> Tuple[_SnapVol26, pathlib.Path, pathlib.Path]:
        vol = _SnapVol26(tmp_path / f"{sub}_mnt", tmp_path / f"{sub}_bak")
        gr = vol.mnt / "spend_guard"
        lp = gr / "account_spend_ledger.json"
        rev = execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="bootstrap"
        )["ledger_state_sha256"]
        raw_pre, raw_rates = _make_raw_pre_snapshot("14.12")
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="reserve",
            attempt_id=attempt_id, mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd="14.12", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token=f"tok_{attempt_id}_12345",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T03:54:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev,
            billing_pre_raw_summary=raw_pre, billing_pre_rates=raw_rates,
            now_utc=_dt.datetime(2026, 11, 25, 3, 54, 30, tzinfo=_dt.timezone.utc),
        )
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="claim",
            attempt_id=attempt_id, mode="preflight", max_allocation_minutes=10,
            ticket_token=f"tok_{attempt_id}_12345", expected_authority_code_sha256=auth_a,
            modal_app_id=app_id, now_utc=_dt.datetime(2026, 11, 25, 3, 55, 0, tzinfo=_dt.timezone.utc),
        )
        write_volume_terminal_marker(gr, attempt_id, {
            "attempt_id": attempt_id, "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T03:55:00Z", "terminal_utc": "2026-11-25T03:59:59Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 299_000_000_000, "pre_commit_container_s": 299.0, "fatal_error": None,
            "modal_app_id": app_id,
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        vol.commit()
        return vol, gr, lp

    def _make_ev(
        lp: pathlib.Path,
        gr: pathlib.Path,
        attempt_id: str,
        app_id: str,
        *,
        cost_str: str = "0.7854",
        post_start: str = "2026-11-25T04:01:00Z",
        post_end: str = "2026-11-25T04:01:02Z",
    ) -> Dict[str, Any]:
        ev = _make_verified_billing_evidence(lp, attempt_id, cost_str=cost_str, app_id=app_id, guard_root=gr)
        ev["run_started_utc"] = "2026-11-25T03:54:50Z"
        ev["run_finished_utc"] = "2026-11-25T03:59:59Z"
        ev["resource_window_started_utc"] = "2026-11-25T03:55:00Z"
        ev["resource_window_finished_utc"] = "2026-11-25T03:59:59Z"
        ev["billing_post"]["queried_started_utc"] = post_start
        ev["billing_post"]["queried_utc"] = post_end
        c_h100 = str(Decimal(cost_str) - Decimal("0.0200"))
        ev["billing_report_rows"] = [
            {"object_id": app_id, "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": c_h100},
            {"object_id": app_id, "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.0100"},
            {"object_id": app_id, "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.0100"},
        ]
        return ev

    # --- 1. P0-1: Combined single-request escalation ($1.25) + identical old $0.7854 report MUST HOLD ---
    for req_bst in ("verified_zero_billed_attributed_credit_only", None):
        tag = "bst_ver" if req_bst is not None else "bst_none"
        vol1, gr1, lp1 = _setup_preflight(f"p01_{tag}", f"att_r26_p1_{tag}", f"ap-r26-p1-{tag}")
        ev1_orig = _make_ev(lp1, gr1, f"att_r26_p1_{tag}", f"ap-r26-p1-{tag}", cost_str="0.7854")
        rec1_v = execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id=f"att_r26_p1_{tag}", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev1_orig,
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec1_v["billing_authority_verified"] is True

        commits_before = vol1.commits
        if req_bst is not None:
            with pytest.raises(ReconcileRejectedAfterAdversePersistError):
                execute_spend_authority_op(
                    vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
                    attempt_id=f"att_r26_p1_{tag}", requested_status="completed_ok", observed_cost_usd="1.25",
                    expected_authority_code_sha256=auth_a,
                    billing_status=req_bst,
                    billing_evidence=_copy.deepcopy(ev1_orig),
                    now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
                )
        else:
            rec1_h = execute_spend_authority_op(
                vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
                attempt_id=f"att_r26_p1_{tag}", requested_status="completed_ok", observed_cost_usd="1.25",
                expected_authority_code_sha256=auth_a,
                billing_status=None,
                billing_evidence=_copy.deepcopy(ev1_orig),
                now_utc=_dt.datetime(2026, 11, 25, 4, 2, 0, tzinfo=_dt.timezone.utc),
            )["reconciliation"]
            assert rec1_h["billing_authority_verified"] is False
        assert vol1.commits > commits_before
        st1 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
        row1 = st1["ledger"]["attempts"][f"att_r26_p1_{tag}"]
        assert row1["reconciled_cost_usd"] == 1.25
        assert row1["billing_authority_verified"] is False
        assert row1["billing_status"] == "hold_unverifiable_post_run_billing"
        assert row1["billing_clearance_min_post_queried_utc"] == "2026-11-25T04:01:00Z"
        assert row1["billing_required_verified_exposure_exact"] == "1.25"
        # Next preflight admission MUST be blocked!
        raw_pre_n, raw_rates_n = _make_raw_pre_snapshot("12.87")
        with pytest.raises(RuntimeError, match="unresolved billing_status|HOLD"):
            execute_spend_authority_op(
                vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
                attempt_id=f"att_r26_next_{tag}", mode="preflight", max_allocation_minutes=10,
                remaining_free_credit_usd="12.87", caller_budget_cap_usd=11.50,
                observed_all_in_rate_usd_hr="4.7124", ticket_token=f"tok_next_{tag}_12345",
                expected_authority_code_sha256=auth_a,
                billing_pre_queried_utc="2026-11-25T04:02:10Z", billing_pre_cycle_month="2026-11",
                billing_pre_ledger_state_sha256=st1["ledger_state_sha256"],
                billing_pre_raw_summary=raw_pre_n, billing_pre_rates=raw_rates_n,
                now_utc=_dt.datetime(2026, 11, 25, 4, 2, 15, tzinfo=_dt.timezone.utc),
            )
        # Re-clear cleanly ONLY with strictly newer report attributing $1.25!
        ev1_fresh = _make_ev(
            lp1, gr1, f"att_r26_p1_{tag}", f"ap-r26-p1-{tag}",
            cost_str="1.2500", post_start="2026-11-25T04:05:00Z", post_end="2026-11-25T04:05:02Z",
        )
        rec1_ok = execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id=f"att_r26_p1_{tag}", requested_status="completed_ok", observed_cost_usd="1.25",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev1_fresh,
            now_utc=_dt.datetime(2026, 11, 25, 4, 5, 5, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec1_ok["billing_authority_verified"] is True
        assert rec1_ok["billing_verified_post_queried_utc"] == "2026-11-25T04:05:00Z"

    # --- 2. P0-2: Authority clock resampled under lock AFTER ledger load catches expiry & sets claimed_utc ---
    vol2 = _SnapVol26(tmp_path / "p02_mnt", tmp_path / "p02_bak")
    gr2 = vol2.mnt / "spend_guard"
    lp2 = gr2 / "account_spend_ledger.json"
    rev2 = execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="bootstrap"
    )["ledger_state_sha256"]
    raw_pre2, raw_rates2 = _make_raw_pre_snapshot("14.12")
    # Pre-snapshot at 14:00:00Z -> expires at 14:15:00Z (900s freshness limit)!
    execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reserve",
        attempt_id="att_r26_clk", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="14.12", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_r26_clk_1234567",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T14:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev2,
        billing_pre_raw_summary=raw_pre2, billing_pre_rates=raw_rates2,
        now_utc=_dt.datetime(2026, 11, 25, 14, 14, 0, tzinfo=_dt.timezone.utc),
    )
    t_1459 = _dt.datetime(2026, 11, 25, 14, 14, 59, tzinfo=_dt.timezone.utc).timestamp()
    t_1501 = _dt.datetime(2026, 11, 25, 14, 15, 1, tzinfo=_dt.timezone.utc).timestamp()
    t_1450 = _dt.datetime(2026, 11, 25, 14, 14, 50, tzinfo=_dt.timezone.utc).timestamp()
    t_1458 = _dt.datetime(2026, 11, 25, 14, 14, 58, tzinfo=_dt.timezone.utc).timestamp()
    orig_time_fn = _sg.time.time
    try:
        # (2a) Pre-lock check sees 14:14:59Z, post-load inside-lock check sees 14:15:01Z -> BOTH ops refuse!
        for clk_op in ("check_claim_admissible", "claim"):
            ticks = iter([t_1459, t_1501, t_1501])
            _sg.time.time = lambda _it=ticks: next(_it, t_1501)  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="expired"):
                execute_spend_authority_op(
                    vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op=clk_op,
                    attempt_id="att_r26_clk", mode="preflight", max_allocation_minutes=10,
                    ticket_token="tok_r26_clk_1234567", expected_authority_code_sha256=auth_a,
                    modal_app_id=("ap-r26-clk" if clk_op == "claim" else None),
                    now_utc=None,
                )
        # (2b) Pre-lock sees 14:14:50Z, post-load sees 14:14:58Z (still valid) -> claimed_utc == 14:14:58Z!
        ticks_ok = iter([t_1450, t_1458, t_1458])
        _sg.time.time = lambda _it=ticks_ok: next(_it, t_1458)  # type: ignore[assignment]
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="claim",
            attempt_id="att_r26_clk", mode="preflight", max_allocation_minutes=10,
            ticket_token="tok_r26_clk_1234567", expected_authority_code_sha256=auth_a,
            modal_app_id="ap-r26-clk", now_utc=None,
        )
    finally:
        _sg.time.time = orig_time_fn  # type: ignore[assignment]
    st2 = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="status")
    assert st2["ledger"]["attempts"]["att_r26_clk"]["claimed_utc"] == "2026-11-25T14:14:58Z"
    cl2_disk = _json.loads((vol2.backing / "spend_guard" / "claimed" / "att_r26_clk.claim.json").read_text(encoding="utf-8"))
    assert cl2_disk["claimed_utc"] == "2026-11-25T14:14:58Z"

    # --- 3. P0-3: Recovery enforces ledger/claim claimed_utc equality & earliest-start containment ---
    vol3, gr3, lp3 = _setup_preflight("p03", "att_r26_p3", "ap-r26-p3")
    ev3 = _make_ev(lp3, gr3, "att_r26_p3", "ap-r26-p3")
    rec3 = execute_spend_authority_op(
        vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="reconcile",
        attempt_id="att_r26_p3", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev3,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec3["billing_authority_verified"] is True
    # (3a) Edit ONLY durable claim claimed_utc -> 02:59:59Z: recovery MUST FAIL!
    cl3_path = vol3.backing / "spend_guard" / "claimed" / "att_r26_p3.claim.json"
    cl3_orig = _json.loads(cl3_path.read_text(encoding="utf-8"))
    cl3_earlier = dict(cl3_orig)
    cl3_earlier["claimed_utc"] = "2026-11-25T02:59:59Z"
    cl3_path.write_text(_json.dumps(cl3_earlier), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT.*claimed_utc"):
        execute_spend_authority_op(vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="status")
    # (3b) Edit BOTH ledger & claim claimed_utc -> 02:59:59Z while billing_window_start_utc=03:55:00Z -> MUST FAIL!
    lp3_bak = vol3.backing / "spend_guard" / "account_spend_ledger.json"
    led3_obj = _json.loads(lp3_bak.read_text(encoding="utf-8"))
    led3_obj["attempts"]["att_r26_p3"]["claimed_utc"] = "2026-11-25T02:59:59Z"
    lp3_bak.write_text(_json.dumps(led3_obj), encoding="utf-8")
    with pytest.raises(RuntimeError, match="LEDGER CORRUPT.*earliest start"):
        execute_spend_authority_op(vol=vol3, guard_root=gr3, account_ledger=lp3, authority_sha=auth_a, op="status")

    # --- 4. P0-4: Interrupted teardown (KeyboardInterrupt & closed-handle ValueError on proc.pid) ---
    class _InterruptProcStub:
        def __init__(
            self,
            pid: int,
            *,
            interrupt_on_term: bool = False,
            closed_pid: bool = False,
            killable: bool = False,
        ) -> None:
            self._pid = pid
            self._alive = True
            self._interrupt_on_term = interrupt_on_term
            self._closed_pid = closed_pid
            self._killable = killable
            self.terminated = False

        @property
        def pid(self) -> int:
            if self._closed_pid:
                raise ValueError("process object is closed")
            return self._pid

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            if self._interrupt_on_term:
                raise KeyboardInterrupt("injected_teardown_interrupt")
            if self._killable:
                self.terminated = True
                self._alive = False

        def kill(self) -> None:
            if self._interrupt_on_term:
                raise KeyboardInterrupt("injected_teardown_interrupt")
            if self._killable:
                self.terminated = True
                self._alive = False

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    # (4a) KeyboardInterrupt on slot 0 during BOTH initial close() AND already_closed retry!
    for already_cl in (False, True):
        pool_ki = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
        ki_dir = pathlib.Path(pool_ki._tmp_dir.name)  # type: ignore[union-attr]
        assert pool_ki._slots[0].shutdown() is True
        p_ki0 = _InterruptProcStub(99301, interrupt_on_term=True)
        p_ki1 = _InterruptProcStub(99302, killable=False)
        s_ki0 = _WorkerSlot(0, pool_ki._ctx, "local_sqlite", pool_ki.fixture_root, pool_ki.work_root, None, auto_spawn=False, tmp_dir_owner=pool_ki._tmp_dir)
        s_ki1 = _WorkerSlot(1, pool_ki._ctx, "local_sqlite", pool_ki.fixture_root, pool_ki.work_root, None, auto_spawn=False, tmp_dir_owner=pool_ki._tmp_dir)
        s_ki0.proc, s_ki0.pid = p_ki0, 99301
        s_ki1.proc, s_ki1.pid = p_ki1, 99302
        pool_ki._slots = [s_ki0, s_ki1]
        if already_cl:
            pool_ki._closed = True
        with pytest.raises(KeyboardInterrupt, match="injected_teardown_interrupt"):
            pool_ki.close()
        del pool_ki
        _gc.collect()
        surv_ki = get_unterminated_worker_slots()
        assert any(s.proc is p_ki0 for s in surv_ki)
        assert any(s.proc is p_ki1 for s in surv_ki)
        assert ki_dir.is_dir(), f"tmp_dir lost after KeyboardInterrupt (already_closed={already_cl})"
        p_ki0._alive = False
        assert ki_dir.is_dir()
        p_ki1._alive = False
        assert not any(s.proc in (p_ki0, p_ki1) for s in get_unterminated_worker_slots())
        assert not ki_dir.exists()

    # (4b) Closed-handle ValueError reading proc.pid on slot 0 MUST NOT skip slot 1!
    pool_ve = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
    ve_dir = pathlib.Path(pool_ve._tmp_dir.name)  # type: ignore[union-attr]
    assert pool_ve._slots[0].shutdown() is True
    p_ve0 = _InterruptProcStub(99401, closed_pid=True, killable=False)
    p_ve1 = _InterruptProcStub(99402, killable=True)
    s_ve0 = _WorkerSlot(0, pool_ve._ctx, "local_sqlite", pool_ve.fixture_root, pool_ve.work_root, None, auto_spawn=False, tmp_dir_owner=pool_ve._tmp_dir)
    s_ve1 = _WorkerSlot(1, pool_ve._ctx, "local_sqlite", pool_ve.fixture_root, pool_ve.work_root, None, auto_spawn=False, tmp_dir_owner=pool_ve._tmp_dir)
    s_ve0.proc, s_ve0.pid = p_ve0, 99401
    s_ve1.proc, s_ve1.pid = p_ve1, 99402
    pool_ve._slots = [s_ve0, s_ve1]
    with pytest.raises(RuntimeError, match="could not confirm worker death on slot\\(s\\) \\[0\\]"):
        pool_ve.close()
    assert p_ve1.terminated is True and p_ve1.is_alive() is False
    del pool_ve
    _gc.collect()
    assert ve_dir.is_dir()
    p_ve0._alive = False
    assert not any(s.proc is p_ve0 for s in get_unterminated_worker_slots())
    assert not ve_dir.exists()

    # (4c) Constructor unwind KeyboardInterrupt on slot 0 retains unvisited slot 1 + tmp_dir!
    p_uw0 = _InterruptProcStub(99501, interrupt_on_term=True)
    p_uw1 = _InterruptProcStub(99502, killable=False)
    uw_dirs: List[pathlib.Path] = []
    orig_ws_spawn = _WorkerSlot.spawn

    def _uw_spawn(self_slot: Any) -> None:
        if self_slot.slot_id == 0:
            self_slot.proc, self_slot.pid = p_uw0, 99501
            if self_slot._tmp_dir_owner is not None:
                uw_dirs.append(pathlib.Path(self_slot._tmp_dir_owner.name))
            return
        if self_slot.slot_id == 1:
            self_slot.proc, self_slot.pid = p_uw1, 99502
            return
        raise RuntimeError("injected_slot2_boot_failure")

    _WorkerSlot.spawn = _uw_spawn  # type: ignore[assignment]
    try:
        with pytest.raises(KeyboardInterrupt, match="injected_teardown_interrupt"):
            IsolatedAppWorldPool(num_workers=3, backend="local_sqlite")
    finally:
        _WorkerSlot.spawn = orig_ws_spawn  # type: ignore[assignment]
    _gc.collect()
    assert len(uw_dirs) == 1 and uw_dirs[0].is_dir()
    surv_uw = get_unterminated_worker_slots()
    assert any(s.proc is p_uw0 for s in surv_uw)
    assert any(s.proc is p_uw1 for s in surv_uw)
    p_uw0._alive = False
    p_uw1._alive = False
    assert not any(s.proc in (p_uw0, p_uw1) for s in get_unterminated_worker_slots())
    assert not uw_dirs[0].exists()

    # --- 5. P1/Dim 3: Atomic fork handoff NEVER double-counts a completed C3 summary on concurrent timeout ---
    t_fk26 = make_synthetic_appworld_split("dev")[0]
    tok_fk26 = MockTestTokenizer()
    h_fk_c0 = HarnessConfig(
        name="C0_full_history", strategy="full_history", max_steps=5, max_context_tokens=4096, max_generation_tokens=16
    )
    h_fk_c3 = HarnessConfig(
        name="C3_working_memory", strategy="working_memory", max_steps=5, max_context_tokens=4096,
        max_generation_tokens=16, compaction_trigger_tokens=50, compaction_keep_recent=1,
    )
    hang_after_fork = _th.Event()
    recorded_sum_pt: List[int] = []

    class _ForkHandoffTimeoutStub(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_fk26)
            self._c0_calls = 0

        def generate_raw_from_token_ids(
            self, token_ids: Tuple[int, ...], *args: Any, **kwargs: Any
        ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
            s_txt = "Compact summary."
            c_ids = tuple(tok_fk26.encode_text(s_txt))
            recorded_sum_pt.append(len(token_ids))
            return (s_txt, len(token_ids), len(c_ids), 0, c_ids, 1.0)

        def generate_from_token_ids(
            self, token_ids: Tuple[int, ...], rendered_text: str, *args: Any, branch_name: str = "", **kwargs: Any
        ) -> LLMResponse:
            if "C3_working_memory" in branch_name:
                # Child C3 hangs after fork so BOTH parent C0 and child C3 time out!
                hang_after_fork.wait(timeout=2.5)
            else:
                self._c0_calls += 1
                if self._c0_calls >= 3:
                    # Parent C0 hangs on the exact step it just forked child C3!
                    hang_after_fork.wait(timeout=2.5)
            return LLMResponse(
                assistant_text="```python\nprint('" + ("q" * 60) + "')\n```",
                action_code="print('" + ("q" * 60) + "')",
                prompt_tokens=len(token_ids),
                completion_tokens=4,
                kv_cached_tokens=0,
                simulated_or_wall_ms=1.0,
                completion_token_ids=(1, 2, 3, 4),
            )

    stub_fk26 = _ForkHandoffTimeoutStub()
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=3.0) as pool_fk26:
        with pytest.raises(RuntimeError) as exc_fk26_info:
            run_parallel_forked_cohort(
                pool=pool_fk26,
                tasks=[t_fk26],
                harnesses=[h_fk_c0, h_fk_c3],
                tokenizer=tok_fk26,
                llm=stub_fk26,
                experiment_prefix="r26_fork_handoff",
                step_timeout_s=0.25,
                task_timeout_s=0.60,
            )
        hang_after_fork.set()
        pool_fk26.drain_outstanding_callbacks(2.0)

    assert len(recorded_sum_pt) == 1
    fk26_snaps = getattr(exc_fk26_info.value, "failed_branch_telemetry", ())
    assert len(fk26_snaps) >= 1
    tot_sum_completed = sum(int(sn["summarizer_calls_completed"]) for sn in fk26_snaps)
    tot_sum_pt = sum(int(sn["completed_summarizer_prompt_tokens"]) for sn in fk26_snaps)
    assert tot_sum_completed == 1, f"Expected exactly 1 completed summary across all snapshots, got {fk26_snaps!r}"
    assert tot_sum_pt == recorded_sum_pt[0], (tot_sum_pt, recorded_sum_pt, fk26_snaps)


def test_s2_r27_regressions_unposted_alloc_credit_debit_first_poll_interrupt_like_for_like_deltas_and_sealed_handoff(
    tmp_path: pathlib.Path,
) -> None:
    """
    S2-R27 blind-audit regression suite:
      1. P0-1: (a) Preflight sampling 300s ($0.3927) with terminal marker at 320s ($0.4189) and return at
                   321s ($0.4202): partial $0.3927 report FAILS initial clearance so subsequent Path D
                   reserve/check/claim against apparent $8.9536 remaining free credit is REFUSED;
               (b) Report posting $0.4189 (320s) clears with unresolved tail $0.0013 (321s - 320s) STILL
                   debited against next credit snapshot ($8.9536 - $0.0013 < $8.9536 -> Path D REFUSED);
                   full $0.4202 posting leaves $0 unresolved and admits Path D cleanly;
               (c) 10 min of pre-allocation client queue time (run_started=02:50Z, alloc_start=03:00Z,
                   300s container) is NOT priced as GPU time ($0.3927 report clears with $0 unresolved).
      2. P0-2: KeyboardInterrupt raised during the VERY FIRST `is_alive()` registration poll (both via
               pool.close() and direct _register_unterminated_worker_slots) retains ALL workers and
               NEVER deletes the shared TemporaryDirectory until both workers confirm death.
      3. P1 #1: Pre-existing provider rounding gap ($16.03799698 breakdown vs $16.03575584 top-level)
                is NOT counted as new run spend under like-for-like deltas (0 on unchanged summary;
                exact $8.953 on a $8.953 run clears without spurious HOLD).
      4. P1 #2 / Dim 3: Snapshot-BEFORE-handoff interleaving seals `ownership_sealed=True` under `tel_lock`
                        so a still-running callback reaching fork handoff after parent timeout does NOT
                        spawn a duplicate child or double-count C3's completed summary!
    """
    import copy as _copy
    import datetime as _dt
    from decimal import Decimal
    import gc as _gc
    import multiprocessing as _mp
    import shutil as _shutil
    import tempfile as _tempfile
    import threading as _th
    import time as _time
    from gateaudit.appworld_pool import (
        IsolatedAppWorldPool,
        _WorkerSlot,
        _register_unterminated_worker_slots,
        get_unterminated_worker_slots,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig
    from gateaudit.live_sglang import SGLangHTTPClient, run_parallel_forked_cohort
    from gateaudit.spend_guard import (
        ReconcileRejectedAfterAdversePersistError,
        apply_post_run_billing_compliance,
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    auth_a = "a" * 64

    class _SnapVol27:
        def __init__(self, mnt: pathlib.Path, backing: pathlib.Path) -> None:
            self.mnt = mnt
            self.backing = backing
            self.commits = 0
            self.mnt.mkdir(parents=True, exist_ok=True)
            self.backing.mkdir(parents=True, exist_ok=True)

        def reload(self) -> None:
            for item in list(self.mnt.iterdir()):
                if item.is_dir():
                    _shutil.rmtree(item)
                else:
                    item.unlink()
            for item in self.backing.iterdir():
                dst = self.mnt / item.name
                if item.is_dir():
                    _shutil.copytree(item, dst)
                else:
                    _shutil.copy2(item, dst)

        def commit(self) -> None:
            self.commits += 1
            for item in list(self.backing.iterdir()):
                if item.is_dir():
                    _shutil.rmtree(item)
                else:
                    item.unlink()
            for item in self.mnt.iterdir():
                dst = self.backing / item.name
                if item.is_dir():
                    _shutil.copytree(item, dst)
                else:
                    _shutil.copy2(item, dst)

    def _raw_sum_used(used_str: str) -> Dict[str, Any]:
        from decimal import ROUND_DOWN as _RD
        u = Decimal(used_str)
        # Floor credits to whole cent within Modal's $0.01 rounding quantum (gap <= $0.01)
        c_cent = u.quantize(Decimal("0.01"), rounding=_RD)
        return {
            "metered_cost": f"{u:.8f}",
            "billed_cost": "0E-8",
            "adjustments": {
                "credits": f"-{c_cent:.8f}",
                "plan_cost": "0E-8",
                "free_storage": "0E-8",
                "network_egress_allowance": "0E-8",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": f"{u:.8f}",
                "deployed_apps": "0E-8",
                "volumes": "0E-8",
                "network_egress": "0E-8",
                "llm_tokens": "0E-8",
            },
        }

    rates_27 = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.04730", "mem_gib_hour_cost": "0.00800"}

    def _setup_pf_case(
        sub: str,
        *,
        pre_used: str,
        alloc_start: str,
        term_utc: str,
        pre_commit_s: float,
    ) -> Tuple[_SnapVol27, pathlib.Path, pathlib.Path, Dict[str, Any]]:
        vol = _SnapVol27(tmp_path / f"{sub}_mnt", tmp_path / f"{sub}_bak")
        gr = vol.mnt / "spend_guard"
        lp = gr / "account_spend_ledger.json"
        rev = execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="bootstrap"
        )["ledger_state_sha256"]
        raw_pre = _raw_sum_used(pre_used)
        parsed_pre = parse_and_validate_modal_billing(
            raw_pre, rates_27, platform_timeout_s=600,
            now_utc=_dt.datetime(2026, 11, 25, 2, 50, 0, tzinfo=_dt.timezone.utc),
            enforce_free_credit_policy=True,
        )
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="reserve",
            attempt_id=f"pf_{sub}", mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd=parsed_pre["remaining_free_credit_exact"],
            caller_budget_cap_usd=11.50, observed_all_in_rate_usd_hr="4.7124",
            ticket_token=f"tok_pf_{sub}_123456", expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T02:50:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=rev,
            billing_pre_raw_summary=raw_pre, billing_pre_rates=rates_27,
            now_utc=_dt.datetime(2026, 11, 25, 2, 50, 10, tzinfo=_dt.timezone.utc),
        )
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="claim",
            attempt_id=f"pf_{sub}", mode="preflight", max_allocation_minutes=10,
            ticket_token=f"tok_pf_{sub}_123456", expected_authority_code_sha256=auth_a,
            modal_app_id=f"ap-pf-{sub}", now_utc=_dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc),
        )
        write_volume_terminal_marker(gr, f"pf_{sub}", {
            "attempt_id": f"pf_{sub}", "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": alloc_start, "terminal_utc": term_utc,
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": int(pre_commit_s * 1_000_000_000),
            "pre_commit_container_s": pre_commit_s, "fatal_error": None,
            "modal_app_id": f"ap-pf-{sub}",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        vol.commit()
        return vol, gr, lp, parsed_pre

    def _make_pf_ev(
        sub: str,
        parsed_pre: Dict[str, Any],
        *,
        pre_used: str,
        posted_cost: str,
        run_started: str,
        run_finished: str,
        alloc_start: str,
        term_utc: str,
        container_min_cost: str,
    ) -> Dict[str, Any]:
        post_used = str(Decimal(pre_used) + Decimal(posted_cost))
        raw_post = _raw_sum_used(post_used)
        parsed_post, err = parse_post_run_modal_billing_best_effort(
            summary_obj=raw_post,
            summary_queried_utc="2026-11-25T04:01:02Z",
            summary_started_utc="2026-11-25T04:01:00Z",
            rates_obj=None,
            require_rates=False,
        )
        assert err is None and parsed_post is not None
        h100_c = str(Decimal(posted_cost) - Decimal("0.0200"))
        return {
            "attempt_id": f"pf_{sub}",
            "app_id": f"ap-pf-{sub}",
            "billing_pre": parsed_pre,
            "billing_post": parsed_post,
            "billing_error": None,
            "run_started_utc": run_started,
            "run_finished_utc": run_finished,
            "resource_window_started_utc": alloc_start,
            "resource_window_finished_utc": term_utc,
            "billing_report_rows": [
                {"object_id": f"ap-pf-{sub}", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": h100_c},
                {"object_id": f"ap-pf-{sub}", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.0100"},
                {"object_id": f"ap-pf-{sub}", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.0100"},
            ],
            "billing_report_error": None,
            "container_min_cost_usd": container_min_cost,
        }

    # --- 1a. P0-1 exact reproduction: 300s sample ($0.3927), 320s marker ($0.4189), 321s return ($0.4202) ---
    vol1a, gr1a, lp1a, pre1a = _setup_pf_case(
        "1a", pre_used="20.6537", alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z", pre_commit_s=300.0
    )
    ev1a_partial = _make_pf_ev(
        "1a", pre1a, pre_used="20.6537", posted_cost="0.3927",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:21Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.3927",
    )
    with pytest.raises(ReconcileRejectedAfterAdversePersistError):
        execute_spend_authority_op(
            vol=vol1a, guard_root=gr1a, account_ledger=lp1a, authority_sha=auth_a, op="reconcile",
            attempt_id="pf_1a", requested_status="completed_ok", observed_cost_usd="0.3927",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev1a_partial,
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )
    st1a = execute_spend_authority_op(vol=vol1a, guard_root=gr1a, account_ledger=lp1a, authority_sha=auth_a, op="status")
    assert st1a["ledger"]["attempts"]["pf_1a"]["billing_authority_verified"] is False
    # Next Path D admission against apparent $8.9536 remaining MUST be refused!
    raw_next_1a = _raw_sum_used("21.0464")
    with pytest.raises(RuntimeError, match="unresolved billing_status|HOLD|effective remaining free credit"):
        execute_spend_authority_op(
            vol=vol1a, guard_root=gr1a, account_ledger=lp1a, authority_sha=auth_a, op="reserve",
            attempt_id="pd_1a", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="8.9536", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pd_1a_12345678",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T04:02:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st1a["ledger_state_sha256"],
            billing_pre_raw_summary=raw_next_1a, billing_pre_rates=rates_27,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 5, tzinfo=_dt.timezone.utc),
        )

    # --- 1b. P0-1 unresolved tail exposure: $0.4189 posted (320s) vs 321s return ($0.4202 -> $0.0013 tail!) ---
    vol1b, gr1b, lp1b, pre1b = _setup_pf_case(
        "1b", pre_used="20.6275", alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z", pre_commit_s=320.0
    )
    ev1b_320 = _make_pf_ev(
        "1b", pre1b, pre_used="20.6275", posted_cost="0.4189",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:21Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.4189",
    )
    rec1b = execute_spend_authority_op(
        vol=vol1b, guard_root=gr1b, account_ledger=lp1b, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_1b", requested_status="completed_ok", observed_cost_usd="0.4189",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev1b_320,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec1b["billing_authority_verified"] is True
    assert rec1b["billing_posted_attributed_cost_exact"] == "0.4189"
    # 321s whole-second wall interval + 1s conservative timestamp-precision bound = 322s ($0.421498) -> $0.002598 unresolved!
    assert Decimal(rec1b["billing_unresolved_allocation_exposure_exact"]) == Decimal("0.002598")
    st1b = execute_spend_authority_op(vol=vol1b, guard_root=gr1b, account_ledger=lp1b, authority_sha=auth_a, op="status")
    # Apparent remaining credit $8.9536 minus $0.0026 unresolved tail = $8.9510 < $8.9536 -> Path D REFUSED!
    raw_next_1b = _raw_sum_used("21.0464")
    with pytest.raises(RuntimeError, match="effective remaining free credit"):
        execute_spend_authority_op(
            vol=vol1b, guard_root=gr1b, account_ledger=lp1b, authority_sha=auth_a, op="reserve",
            attempt_id="pd_1b_tight", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="8.9536", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pd_1b_12345678",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T04:02:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st1b["ledger_state_sha256"],
            billing_pre_raw_summary=raw_next_1b, billing_pre_rates=rates_27,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 5, tzinfo=_dt.timezone.utc),
        )

    # --- 1c. P0-1 client queue time NOT priced as GPU time (02:50Z submit, 03:00Z alloc, 300s run) ---
    vol1c, gr1c, lp1c, pre1c = _setup_pf_case(
        "1c", pre_used="20.0000", alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:00Z", pre_commit_s=300.0
    )
    ev1c_queue = _make_pf_ev(
        "1c", pre1c, pre_used="20.0000", posted_cost="0.3927",
        run_started="2026-11-25T02:50:00Z", run_finished="2026-11-25T03:05:00Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:00Z",
        container_min_cost="0.3927",
    )
    rec1c = execute_spend_authority_op(
        vol=vol1c, guard_root=gr1c, account_ledger=lp1c, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_1c", requested_status="completed_ok", observed_cost_usd="0.3927",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev1c_queue,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec1c["billing_authority_verified"] is True
    # 10 minutes ($0.7854) of client queue time is NEVER priced; only the <=1s whole-second precision
    # margin ($0.001309 for 301s vs 300s) can remain unresolved without a 301s posting!
    assert Decimal(rec1c["billing_unresolved_allocation_exposure_exact"]) == Decimal("0.001309")

    # --- 2. P0-2: KeyboardInterrupt during VERY FIRST `is_alive()` registration poll ---
    class _FirstPollInterruptProc:
        def __init__(self, pid: int, *, fail_first_poll: bool = False) -> None:
            self.pid = pid
            self._alive = True
            self._fail_first_poll = fail_first_poll
            self.poll_calls = 0

        def is_alive(self) -> bool:
            self.poll_calls += 1
            if self._fail_first_poll and self.poll_calls == 1:
                raise KeyboardInterrupt("injected_first_poll_interrupt")
            return self._alive

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    # (2a) Direct `_register_unterminated_worker_slots` interrupted on very first `is_alive()` poll!
    td_fp = _tempfile.TemporaryDirectory(prefix="gateaudit_r27_fp_")
    td_fp_path = pathlib.Path(td_fp.name)
    ctx_fp = _mp.get_context("spawn")
    s_fp0 = _WorkerSlot(0, ctx_fp, "local_sqlite", tmp_path, td_fp_path, None, auto_spawn=False, tmp_dir_owner=td_fp)
    s_fp1 = _WorkerSlot(1, ctx_fp, "local_sqlite", tmp_path, td_fp_path, None, auto_spawn=False, tmp_dir_owner=td_fp)
    p_fp0 = _FirstPollInterruptProc(99601, fail_first_poll=True)
    p_fp1 = _FirstPollInterruptProc(99602, fail_first_poll=False)
    s_fp0.proc, s_fp0.pid = p_fp0, p_fp0.pid
    s_fp1.proc, s_fp1.pid = p_fp1, p_fp1.pid
    with pytest.raises(KeyboardInterrupt, match="injected_first_poll_interrupt"):
        _register_unterminated_worker_slots([s_fp0, s_fp1], tmp_dir=td_fp, cleanup_on_prune=True)
    assert td_fp_path.is_dir(), "tmp_dir was deleted on first-poll KeyboardInterrupt!"
    surv_fp = get_unterminated_worker_slots()
    assert any(s is s_fp0 for s in surv_fp) and any(s is s_fp1 for s in surv_fp)
    p_fp0._alive = False
    p_fp1._alive = False
    assert not any(s in (s_fp0, s_fp1) for s in get_unterminated_worker_slots())
    assert not td_fp_path.exists()

    # (2b) `pool.close()` interrupted on very first `is_alive()` poll!
    pool_fp = IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
    pool_fp_dir = pathlib.Path(pool_fp._tmp_dir.name)  # type: ignore[union-attr]
    assert pool_fp._slots[0].shutdown() is True
    pc_fp0 = _FirstPollInterruptProc(99701, fail_first_poll=True)
    pc_fp1 = _FirstPollInterruptProc(99702, fail_first_poll=False)
    sc_fp0 = _WorkerSlot(0, pool_fp._ctx, "local_sqlite", pool_fp.fixture_root, pool_fp.work_root, None, auto_spawn=False, tmp_dir_owner=pool_fp._tmp_dir)
    sc_fp1 = _WorkerSlot(1, pool_fp._ctx, "local_sqlite", pool_fp.fixture_root, pool_fp.work_root, None, auto_spawn=False, tmp_dir_owner=pool_fp._tmp_dir)
    sc_fp0.proc, sc_fp0.pid = pc_fp0, pc_fp0.pid
    sc_fp1.proc, sc_fp1.pid = pc_fp1, pc_fp1.pid
    pool_fp._slots = [sc_fp0, sc_fp1]
    with pytest.raises(KeyboardInterrupt, match="injected_first_poll_interrupt"):
        pool_fp.close()
    del pool_fp
    _gc.collect()
    assert pool_fp_dir.is_dir(), "pool_fp tmp_dir was deleted on first-poll KeyboardInterrupt!"
    surv_pc = get_unterminated_worker_slots()
    assert any(s.proc is pc_fp0 for s in surv_pc) and any(s.proc is pc_fp1 for s in surv_pc)
    pc_fp0._alive = False
    pc_fp1._alive = False
    assert not any(s.proc in (pc_fp0, pc_fp1) for s in get_unterminated_worker_slots())
    assert not pool_fp_dir.exists()

    # --- 3. P1 #1: Like-for-like deltas do NOT treat pre-existing provider rounding gap as new spend ---
    raw_pre_gap = {
        "metered_cost": "16.03575584",
        "billed_cost": "0E-8",
        "adjustments": {
            "credits": "-15.93000000",
            "plan_cost": "0E-8",
            "free_storage": "-0.09359099",
            "network_egress_allowance": "-0.01216485",
        },
        "metered_cost_breakdown": {
            "deployed_apps": "0.02206964",
            "ephemeral_apps": "15.91017150",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216485",
            "volumes": "0.09359099",
        },
    }
    b_pre_gap = parse_and_validate_modal_billing(
        raw_pre_gap, rates_27, platform_timeout_s=6840,
        now_utc=_dt.datetime(2026, 11, 26, 12, 0, 0, tzinfo=_dt.timezone.utc),
        enforce_free_credit_policy=True,
    )
    # (3a) Unchanged post-summary -> 0 new spend, diagnostic baseline gap retained separately!
    b_post_same, err_same = parse_post_run_modal_billing_best_effort(
        summary_obj=_copy.deepcopy(raw_pre_gap),
        summary_queried_utc="2026-11-26T14:01:02Z",
        summary_started_utc="2026-11-26T14:01:00Z",
        rates_obj=None,
        require_rates=False,
    )
    assert err_same is None and b_post_same is not None
    res_same: Dict[str, Any] = {}
    obs_same = apply_post_run_billing_compliance(
        res_same,
        billing_pre=b_pre_gap,
        billing_post=b_post_same,
        billing_error=None,
        observed_cost=Decimal("0"),
        auth_projected_max_usd=Decimal("8.9536"),
        app_id="ap-gap-0",
        run_started_utc="2026-11-26T12:05:00Z",
        run_finished_utc="2026-11-26T12:10:00Z",
        billing_report_rows=[],
        billing_report_error=None,
        container_min_cost_usd=Decimal("0"),
    )
    assert res_same["billing_metered_delta_exact"] == "0", res_same
    assert res_same["billing_breakdown_delta_exact"] == "0", res_same
    assert "billing_metered_delta_lower_bound_exact" not in res_same, res_same
    assert res_same["billing_pre_baseline_rounding_gap_exact"] == "0.00224114"
    # (3b) Consistent +$8.953 run -> exact $8.953 exposure (NOT $8.95524114!) clears cleanly!
    raw_post_run = _copy.deepcopy(raw_pre_gap)
    raw_post_run["metered_cost"] = "24.98875584"
    raw_post_run["metered_cost_breakdown"]["ephemeral_apps"] = "24.86317150"
    raw_post_run["adjustments"]["credits"] = "-24.88000000"
    b_post_run, err_run = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_run,
        summary_queried_utc="2026-11-26T14:01:02Z",
        summary_started_utc="2026-11-26T14:01:00Z",
        rates_obj=None,
        require_rates=False,
    )
    assert err_run is None and b_post_run is not None
    res_run: Dict[str, Any] = {}
    obs_run = apply_post_run_billing_compliance(
        res_run,
        billing_pre=b_pre_gap,
        billing_post=b_post_run,
        billing_error=None,
        observed_cost=Decimal("8.9530"),
        auth_projected_max_usd=Decimal("8.9536"),
        app_id="ap-gap-run",
        run_started_utc="2026-11-26T12:05:00Z",
        run_finished_utc="2026-11-26T13:55:00Z",
        billing_report_rows=[
            {"object_id": "ap-gap-run", "interval_start": "2026-11-26T12:00:00", "resource": "H100", "cost": "4.0000"},
            {"object_id": "ap-gap-run", "interval_start": "2026-11-26T12:00:00", "resource": "CPU", "cost": "0.1000"},
            {"object_id": "ap-gap-run", "interval_start": "2026-11-26T12:00:00", "resource": "Memory", "cost": "0.1000"},
            {"object_id": "ap-gap-run", "interval_start": "2026-11-26T13:00:00", "resource": "H100", "cost": "4.5530"},
            {"object_id": "ap-gap-run", "interval_start": "2026-11-26T13:00:00", "resource": "CPU", "cost": "0.1000"},
            {"object_id": "ap-gap-run", "interval_start": "2026-11-26T13:00:00", "resource": "Memory", "cost": "0.1000"},
        ],
        billing_report_error=None,
        container_min_cost_usd=Decimal("8.9530"),
    )
    assert obs_run == Decimal("8.9530"), (obs_run, res_run)
    assert res_run["billing_compliance_passed"] is True

    # --- 4. P1 #2 / Dim 3: Snapshot-BEFORE-handoff seals ownership_sealed under tel_lock ---
    t_sbh = make_synthetic_appworld_split("dev")[0]
    tok_sbh = MockTestTokenizer()
    h_sbh_c0 = HarnessConfig(
        name="C0_full_history", strategy="full_history", max_steps=5, max_context_tokens=4096, max_generation_tokens=16
    )
    h_sbh_c3 = HarnessConfig(
        name="C3_working_memory", strategy="working_memory", max_steps=5, max_context_tokens=4096,
        max_generation_tokens=16, compaction_trigger_tokens=50, compaction_keep_recent=1,
    )
    sum_completed_ev = _th.Event()
    allow_post_summary_continue = _th.Event()
    sbh_sum_pt: List[int] = []

    class _SnapshotBeforeHandoffStub(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_sbh)

        def generate_raw_from_token_ids(
            self, token_ids: Tuple[int, ...], *args: Any, **kwargs: Any
        ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
            s_txt = "Sealed summary."
            c_ids = tuple(tok_sbh.encode_text(s_txt))
            sbh_sum_pt.append(len(token_ids))
            return (s_txt, len(token_ids), len(c_ids), 0, c_ids, 1.0)

        def generate_from_token_ids(
            self, token_ids: Tuple[int, ...], rendered_text: str, *args: Any, **kwargs: Any
        ) -> LLMResponse:
            return LLMResponse(
                assistant_text="```python\nprint('" + ("m" * 60) + "')\n```",
                action_code="print('" + ("m" * 60) + "')",
                prompt_tokens=len(token_ids),
                completion_tokens=4,
                kv_cached_tokens=0,
                simulated_or_wall_ms=1.0,
                completion_token_ids=(1, 2, 3, 4),
            )

    # Wrap tokenizer.render_and_tokenize slightly AFTER C3 completes its summary so parent times out
    # BEFORE `_step_cb` reaches `if len(buckets_order) > 1:`, then resumes `_step_cb` AFTER parent's
    # terminal snapshot sealed `ownership_sealed = True`!
    orig_render = tok_sbh.render_and_tokenize
    delayed_once = [False]

    def _delayed_after_summary(msgs: Any, enable_thinking: bool = True) -> Any:
        out = orig_render(msgs, enable_thinking)
        if sbh_sum_pt and not delayed_once[0]:
            delayed_once[0] = True
            sum_completed_ev.set()
            # Hold callback past step_timeout_s so parent takes terminal snapshot BEFORE fork handoff!
            allow_post_summary_continue.wait(timeout=0.45)
        return out

    tok_sbh.render_and_tokenize = _delayed_after_summary  # type: ignore[method-assign]
    stub_sbh = _SnapshotBeforeHandoffStub()
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=3.0) as pool_sbh:
        with pytest.raises(RuntimeError) as exc_sbh_info:
            run_parallel_forked_cohort(
                pool=pool_sbh,
                tasks=[t_sbh],
                harnesses=[h_sbh_c0, h_sbh_c3],
                tokenizer=tok_sbh,
                llm=stub_sbh,
                experiment_prefix="r27_sbh",
                step_timeout_s=0.18,
                task_timeout_s=0.50,
            )
        allow_post_summary_continue.set()
        pool_sbh.drain_outstanding_callbacks(2.0)

    assert len(sbh_sum_pt) == 1
    sbh_snaps = getattr(exc_sbh_info.value, "failed_branch_telemetry", ())
    assert len(sbh_snaps) >= 1
    assert sum(int(sn["summarizer_calls_completed"]) for sn in sbh_snaps) == 1, sbh_snaps
    assert sum(int(sn["completed_summarizer_prompt_tokens"]) for sn in sbh_snaps) == sbh_sum_pt[0], sbh_snaps


def test_s2_r28_regressions_verified_update_egress_unified_dur_pool_close_watchdog_eval_and_p1s(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    S2-R28 regressions:
      1. P0-1: Bidirectional verified billing updates on the SAME finalized row (posted compute
         decreased -> unresolved debit rises -> next Path D refused; reverse update -> unresolved
         drops to 0 -> next Path D admitted) MUST persist to the ledger, and older verified
         timestamps cannot roll back newer verified accounting.
      2. P0-2: Non-compute charges (e.g. allowance-offset network_egress) MUST NOT erase unresolved
         container compute exposure while still remaining reconciled in total app cost.
      3. P0-3: Unified owner-duration rule across initial settlement, uncertain stops, recovery, and
         finalized replay (marker wall interval enforced identically on replay), plus conservative
         +1s whole-second precision upper bound on recovery without post_commit_container_ns AND
         preservation of exact post_commit_container_ns when supplied.
      4. P0-4: IsolatedAppWorldPool.close() establishes whole-pool ownership BEFORE `_closed=True`
         or active-callback `is_alive()` polling so neither a concurrent dirty-worker respawn nor a
         KeyboardInterrupt at `cb_t.is_alive()` can delete the shared tmp_dir while a sibling lives.
      5. P0-5: WallClockWatchdog enters its cleanup `try/finally` IMMEDIATELY after `Popen` using
         `proc.pid` as initial pgid so KeyboardInterrupt at `os.getpgid` still kills the group.
      6. P0-6: Both real-AppWorld worker paths (`run_episode` & `eval_and_close_session`) strictly
         validate `type(eval_res.success) is bool` via `_extract_strict_eval_tgc_pass` before
         converting to {0, 1}, rejecting `None` and `"false"` as grading errors with zero scored
         checkpoint appended.
      7. P1 #1: Signed baseline rounding gap with named direction reported when `metered > breakdown`.
      8. P1 #2 (Dim 3): Compaction events are published atomically inside `_summ_lock` and frozen
         in the exact same single-cutoff snapshot as summarizer counters (zero mixed-time traces).
      9. P1 #3: Failed Stage E wave preserves completed cell physical-work receipts separately
         without advancing `_ordered_reveal_ledger` or scored checkpoints.
    """
    import datetime as _dt
    import multiprocessing as _mp
    import os as _os
    import subprocess as _subproc
    import threading as _threading
    import time as _time
    import types as _types
    from decimal import Decimal
    from fractions import Fraction

    from gateaudit.appworld_pool import (
        IsolatedAppWorldPool,
        _CLEANUP_OWNED_TMP_DIRS,
        _PROCESS_CB_LOCK,
        _PROCESS_UNTERMINATED_WORKERS,
        _WorkerSlot,
        _extract_strict_eval_tgc_pass,
        _worker_main,
        get_unterminated_worker_slots,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig, MockTestTokenizer
    from gateaudit.live_sglang import (
        SGLangAppWorldBackend,
        WallClockWatchdog,
        _require_strict_ok_binary_outcome,
        run_single_live_cell,
    )
    from gateaudit.runner import TaskDescriptor
    from gateaudit.spend_guard import (
        apply_post_run_billing_compliance,
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    auth_a = "c" * 64
    rates_28 = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }

    class _DummyVol28:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

    def _raw_sum_28(used_str: str, *, egress_str: str = "0.00000000") -> Dict[str, Any]:
        u_dec = Decimal(used_str)
        eg_dec = Decimal(egress_str)
        m_tot = u_dec + eg_dec
        return {
            "metered_cost": f"{m_tot:.8f}",
            "billed_cost": "0.00000000",
            "adjustments": {
                "credits": f"-{u_dec:.8f}",
                "plan_cost": "0.00000000",
                "free_storage": "0.00000000",
                "network_egress_allowance": f"-{eg_dec:.8f}",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": f"{u_dec:.8f}",
                "deployed_apps": "0.00000000",
                "volumes": "0.00000000",
                "network_egress": f"{eg_dec:.8f}",
            },
        }

    def _setup_pf_28(
        label: str,
        *,
        pre_used: str,
        alloc_start: str,
        term_utc: str,
        pre_commit_s: float,
    ) -> Tuple[_DummyVol28, pathlib.Path, pathlib.Path, Dict[str, Any]]:
        gr = tmp_path / f"r28_{label}"
        lp = gr / "ledger.json"
        vol = _DummyVol28()
        execute_spend_authority_op(vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="bootstrap")
        st0 = execute_spend_authority_op(vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="status")
        raw_pre = _raw_sum_28(pre_used)
        rem_pre = str(Decimal("30") - Decimal(pre_used))
        t_res = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="reserve",
            attempt_id=f"pf_{label}", mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd=rem_pre, caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token=f"tok_r28_{label}_123456",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T03:00:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st0["ledger_state_sha256"],
            billing_pre_raw_summary=raw_pre, billing_pre_rates=rates_28,
            now_utc=t_res,
        )
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_a, op="claim",
            attempt_id=f"pf_{label}", mode="preflight", max_allocation_minutes=10,
            ticket_token=f"tok_r28_{label}_123456", expected_authority_code_sha256=auth_a,
            modal_app_id=f"ap-r28-{label}", now_utc=t_res,
        )
        write_volume_terminal_marker(gr, f"pf_{label}", {
            "attempt_id": f"pf_{label}", "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": alloc_start, "terminal_utc": term_utc,
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": int(round(pre_commit_s * 1_000_000_000)),
            "pre_commit_container_s": pre_commit_s, "fatal_error": None,
            "modal_app_id": f"ap-r28-{label}",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        return vol, gr, lp, raw_pre

    def _make_ev_28(
        label: str,
        raw_pre: Dict[str, Any],
        *,
        pre_used: str,
        compute_cost: str,
        egress_cost: str = "0",
        run_started: str,
        run_finished: str,
        alloc_start: str,
        term_utc: str,
        container_min_cost: str,
        post_q_start: str = "2026-11-25T04:01:00Z",
        post_q_end: str = "2026-11-25T04:01:01Z",
        post_commit_ns: Optional[int] = None,
    ) -> Dict[str, Any]:
        c_dec = Decimal(compute_cost)
        eg_dec = Decimal(egress_cost)
        h100_c = c_dec - Decimal("0.0200")
        post_used = str(Decimal(pre_used) + c_dec)
        raw_post = _raw_sum_28(post_used, egress_str=f"{eg_dec:.8f}")
        b_pre = parse_and_validate_modal_billing(
            raw_pre, rates_28, platform_timeout_s=600,
            now_utc=_dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc),
        )
        b_pre["queried_started_utc"] = "2026-11-25T03:00:00Z"
        b_pre["queried_utc"] = "2026-11-25T03:00:00Z"
        b_post, b_err = parse_post_run_modal_billing_best_effort(
            summary_obj=raw_post,
            summary_started_utc=post_q_start,
            summary_queried_utc=post_q_end,
            rates_obj=rates_28,
        )
        assert b_err is None and b_post is not None
        rows = [
            {"object_id": f"ap-r28-{label}", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": str(h100_c)},
            {"object_id": f"ap-r28-{label}", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.0100"},
            {"object_id": f"ap-r28-{label}", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.0100"},
        ]
        if eg_dec > 0:
            rows.append({
                "object_id": f"ap-r28-{label}", "interval_start": "2026-11-25T03:00:00",
                "resource": "NetworkEgress", "cost": str(eg_dec),
            })
        return {
            "attempt_id": f"pf_{label}",
            "app_id": f"ap-r28-{label}",
            "billing_pre": b_pre,
            "billing_post": b_post,
            "billing_error": None,
            "billing_report_rows": rows,
            "billing_report_error": None,
            "run_started_utc": run_started,
            "run_finished_utc": run_finished,
            "resource_window_started_utc": alloc_start,
            "resource_window_finished_utc": term_utc,
            "container_min_cost_usd": container_min_cost,
            "post_commit_container_ns": post_commit_ns,
        }

    # --- 1. P0-1: Bidirectional verified billing updates on the SAME finalized row ---
    # 320s marker, 321s return (+1s precision upper bound -> 322s -> $0.4215)
    vol1, gr1, lp1, pre1 = _setup_pf_28(
        "p01", pre_used="20.6249", alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z", pre_commit_s=320.0
    )
    ev1_full = _make_ev_28(
        "p01", pre1, pre_used="20.6249", compute_cost="0.4215",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:21Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.4189",
        post_q_start="2026-11-25T04:01:00Z", post_q_end="2026-11-25T04:01:01Z",
    )
    rec1_a = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_p01", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev1_full,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec1_a["billing_posted_attributed_cost_exact"] == "0.4215"
    assert rec1_a["billing_unresolved_allocation_exposure_exact"] == "0"

    # Direction A: Correct posted compute DOWN from $0.4215 -> $0.4189 (same row, same cost/status/window!)
    ev1_down = _make_ev_28(
        "p01", pre1, pre_used="20.6249", compute_cost="0.4189",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:21Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.4189",
        post_q_start="2026-11-25T04:02:00Z", post_q_end="2026-11-25T04:02:01Z",
    )
    rec1_b = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_p01", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev1_down,
        now_utc=_dt.datetime(2026, 11, 25, 4, 2, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec1_b["billing_posted_attributed_cost_exact"] == "0.4189"
    assert Decimal(rec1_b["billing_unresolved_allocation_exposure_exact"]) == Decimal("0.002598")
    assert rec1_b["billing_verified_post_queried_utc"] == "2026-11-25T04:02:00Z"

    # Confirm persisted on disk -> next $8.9536 quote against $8.9536 apparent headroom MUST BE REFUSED!
    st1_b = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    assert st1_b["ledger"]["attempts"]["pf_p01"]["billing_unresolved_allocation_exposure_exact"] == "0.002598"
    raw_tight_28 = _raw_sum_28("21.0464")
    with pytest.raises(RuntimeError, match="effective remaining free credit"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
            attempt_id="pd_p01_refused", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="8.9536", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p01_ref_123456",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T04:02:10Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st1_b["ledger_state_sha256"],
            billing_pre_raw_summary=raw_tight_28, billing_pre_rates=rates_28,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 15, tzinfo=_dt.timezone.utc),
        )

    # Older verified snapshot (04:01:00Z < 04:02:00Z) MUST NOT roll back newer verified accounting!
    with pytest.raises(RuntimeError, match="predates already-verified|unverified|billing"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="pf_p01", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev1_full,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 20, tzinfo=_dt.timezone.utc),
        )

    # Direction B (Reverse on the SAME row!): Update posted compute UP from $0.4189 -> $0.4215 at 04:03:00Z!
    ev1_up = _make_ev_28(
        "p01", pre1, pre_used="20.6249", compute_cost="0.4215",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:21Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.4189",
        post_q_start="2026-11-25T04:03:00Z", post_q_end="2026-11-25T04:03:01Z",
    )
    rec1_c = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_p01", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev1_up,
        now_utc=_dt.datetime(2026, 11, 25, 4, 3, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec1_c["billing_posted_attributed_cost_exact"] == "0.4215"
    assert rec1_c["billing_unresolved_allocation_exposure_exact"] == "0"
    assert rec1_c["billing_verified_post_queried_utc"] == "2026-11-25T04:03:00Z"

    # Next $8.9536 quote against $8.9536 headroom MUST NOW BE ADMITTED!
    st1_c = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    res_p01_ok = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
        attempt_id="pd_p01_admitted", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd="8.9536", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p01_adm_123456",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T04:03:10Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st1_c["ledger_state_sha256"],
        billing_pre_raw_summary=raw_tight_28, billing_pre_rates=rates_28,
        now_utc=_dt.datetime(2026, 11, 25, 4, 3, 15, tzinfo=_dt.timezone.utc),
    )
    assert res_p01_ok["reservation"]["attempt_id"] == "pd_p01_admitted"

    # --- 2. P0-2: Non-compute charges (allowance-offset egress) MUST NOT erase unresolved compute ---
    vol2, gr2, lp2, pre2 = _setup_pf_28(
        "p02", pre_used="20.6249", alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z", pre_commit_s=320.0
    )
    ev2_mixed = _make_ev_28(
        "p02", pre2, pre_used="20.6249", compute_cost="0.4189", egress_cost="0.0026",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:21Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.4189",
    )
    rec2 = execute_spend_authority_op(
        vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_p02", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev2_mixed,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec2["billing_authority_verified"] is True
    assert rec2["billing_posted_attributed_cost_exact"] == "0.4189"
    assert Decimal(rec2["billing_unresolved_allocation_exposure_exact"]) == Decimal("0.002598")
    st2 = execute_spend_authority_op(vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="status")
    with pytest.raises(RuntimeError, match="effective remaining free credit"):
        execute_spend_authority_op(
            vol=vol2, guard_root=gr2, account_ledger=lp2, authority_sha=auth_a, op="reserve",
            attempt_id="pd_p02_refused", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="8.9536", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_p02_ref_123456",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T04:02:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st2["ledger_state_sha256"],
            billing_pre_raw_summary=raw_tight_28, billing_pre_rates=rates_28,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 5, tzinfo=_dt.timezone.utc),
        )

    # --- 3a. P0-3: Unified owner-duration rule holds identically on FINALIZED REPLAY ---
    vol3a, gr3a, lp3a, pre3a = _setup_pf_28(
        "p03a", pre_used="20.6000", alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z", pre_commit_s=300.0
    )
    # Initial settlement holds on unposted billing (finalizes compute status as completed_ok)
    rec3a_init = execute_spend_authority_op(
        vol=vol3a, guard_root=gr3a, account_ledger=lp3a, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_p03a", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="hold_unposted_or_unattributable_post_run_billing",
        now_utc=_dt.datetime(2026, 11, 25, 3, 6, 0, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec3a_init["status"] == "completed_ok"
    # On FINALIZED REPLAY, $0.3927 (300s) MUST STILL BE REJECTED because unified marker wall time is 320s ($0.4189)!
    ev3a_300 = _make_ev_28(
        "p03a", pre3a, pre_used="20.6000", compute_cost="0.3927",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:20Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.3927",
    )
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol3a, guard_root=gr3a, account_ledger=lp3a, authority_sha=auth_a, op="reconcile",
            attempt_id="pf_p03a", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev3a_300,
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )

    # --- 3b. P0-3: Whole-second precision upper bound on recovery without post_commit_container_ns ---
    # alloc_start=03:00:00Z (.010), run_finished=03:05:20Z (.990) -> up to 320.98s -> ceiling $0.4202!
    vol3b, gr3b, lp3b, pre3b = _setup_pf_28(
        "p03b", pre_used="20.6275", alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z", pre_commit_s=320.0
    )
    ev3b_rec = _make_ev_28(
        "p03b", pre3b, pre_used="20.6275", compute_cost="0.4189",
        run_started="2026-11-25T02:50:00Z", run_finished="2026-11-25T03:05:20Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.4189", post_commit_ns=None,
    )
    rec3b = execute_spend_authority_op(
        vol=vol3b, guard_root=gr3b, account_ledger=lp3b, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_p03b", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev3b_rec,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec3b["billing_authority_verified"] is True
    assert Decimal(rec3b["billing_unresolved_allocation_exposure_exact"]) == Decimal("0.001289")

    # --- 3c. P0-3: Exact post_commit_container_ns (322.5s -> $0.4222) preserved even if wall delta is 320s ---
    vol3c, gr3c, lp3c, pre3c = _setup_pf_28(
        "p03c", pre_used="20.6000", alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z", pre_commit_s=320.0
    )
    ev3c_short = _make_ev_28(
        "p03c", pre3c, pre_used="20.6000", compute_cost="0.4202",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:20Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.4189", post_commit_ns=322_500_000_000,
    )
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol3c, guard_root=gr3c, account_ledger=lp3c, authority_sha=auth_a, op="reconcile",
            attempt_id="pf_p03c", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev3c_short,
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )
    ev3c_exact = _make_ev_28(
        "p03c", pre3c, pre_used="20.6000", compute_cost="0.4222",
        run_started="2026-11-25T02:59:55Z", run_finished="2026-11-25T03:05:20Z",
        alloc_start="2026-11-25T03:00:00Z", term_utc="2026-11-25T03:05:20Z",
        container_min_cost="0.4189", post_commit_ns=322_500_000_000,
        post_q_start="2026-11-25T04:02:00Z", post_q_end="2026-11-25T04:02:01Z",
    )
    rec3c = execute_spend_authority_op(
        vol=vol3c, guard_root=gr3c, account_ledger=lp3c, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_p03c", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev3c_exact,
        now_utc=_dt.datetime(2026, 11, 25, 4, 2, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec3c["billing_authority_verified"] is True
    assert rec3c["billing_unresolved_allocation_exposure_exact"] == "0"

    # --- 4a. P0-4: Concurrent dirty-worker respawn during pool.close() drain MUST NOT delete tmp_dir ---
    class _SpyTmpDir28:
        def __init__(self) -> None:
            self.cleaned = 0

        def cleanup(self) -> None:
            self.cleaned += 1

    class _StubProc28:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.alive = True

        def is_alive(self) -> bool:
            return self.alive

    class _StubSlot28:
        def __init__(self, slot_id: int, pid: int, *, fail_first_shutdown: bool = False) -> None:
            self.slot_id = slot_id
            self.proc = _StubProc28(pid)
            self.pid = pid
            self.quarantined = False
            self._last_teardown_error: Optional[str] = None
            self._retained_tmp_dir: Any = None
            self._cleanup_tmp_dir_on_prune = False
            self._tmp_dir_owner: Any = None
            self._fail_first = fail_first_shutdown
            self.shutdown_calls = 0

        def shutdown(self) -> bool:
            self.shutdown_calls += 1
            if self._fail_first:
                self._fail_first = False
                self._last_teardown_error = "still_alive_first_try"
                return False
            self.proc.alive = False
            return True

        def kill(self) -> bool:
            self.proc.alive = False
            return True

    pool4a = IsolatedAppWorldPool.__new__(IsolatedAppWorldPool)
    pool4a._lock = _threading.Lock()
    pool4a._lifecycle_lock = _threading.RLock()
    pool4a._closed = False
    pool4a._tmp_dir = _SpyTmpDir28()
    slot4_0 = _StubSlot28(0, 99101, fail_first_shutdown=True)
    slot4_1 = _StubSlot28(1, 99102, fail_first_shutdown=False)
    pool4a._slots = [slot4_0, slot4_1]  # type: ignore[assignment]
    pool4a._active_gate_closers = []
    pool4a._active_cb_threads = {}
    pool4a._outstanding_callbacks = []
    pool4a._callback_drain_timeout_s = 1.0
    pool4a.unterminated_worker_slots = ()
    pool4a.closed_with_outstanding_callbacks = False

    in_drain = _threading.Event()
    release_drain = _threading.Event()

    def _blocking_drain(_t: float) -> bool:
        in_drain.set()
        release_drain.wait(timeout=5.0)
        return False

    pool4a.drain_outstanding_callbacks = _blocking_drain  # type: ignore[method-assign]
    close_err_4a: List[BaseException] = []

    def _run_close_4a() -> None:
        try:
            pool4a.close()
        except BaseException as exc:
            close_err_4a.append(exc)

    t_close4a = _threading.Thread(target=_run_close_4a)
    t_close4a.start()
    assert in_drain.wait(timeout=5.0)
    # Concurrent dirty-worker respawn fires on slot 0 while slot 1 is still alive!
    ok_rs, err_rs = pool4a._safe_respawn_slot(slot4_0)  # type: ignore[arg-type]
    assert ok_rs is False and err_rs is not None
    # Now slot 0 dies while slot 1 is STILL ALIVE; trigger global pruning!
    slot4_0.proc.alive = False
    _ = get_unterminated_worker_slots()
    assert slot4_1.proc.is_alive() is True
    assert pool4a._tmp_dir.cleaned == 0, "Shared tmp_dir MUST NOT be cleaned while sibling slot 1 is alive!"
    release_drain.set()
    t_close4a.join(timeout=5.0)
    assert not close_err_4a
    assert slot4_1.proc.is_alive() is False
    assert pool4a._tmp_dir.cleaned == 1

    # --- 4b. P0-4: KeyboardInterrupt at active callback `cb_t.is_alive()` still tears down & protects tmp_dir ---
    class _InterruptOnAliveThread:
        def __init__(self) -> None:
            self._tripped = False

        def is_alive(self) -> bool:
            if not self._tripped:
                self._tripped = True
                raise KeyboardInterrupt("interrupt_at_cb_is_alive")
            return False

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    pool4b = IsolatedAppWorldPool.__new__(IsolatedAppWorldPool)
    pool4b._lock = _threading.Lock()
    pool4b._lifecycle_lock = _threading.RLock()
    pool4b._closed = False
    pool4b._tmp_dir = _SpyTmpDir28()
    slot4b_0 = _StubSlot28(0, 99103)
    slot4b_1 = _StubSlot28(1, 99104)
    pool4b._slots = [slot4b_0, slot4b_1]  # type: ignore[assignment]
    pool4b._active_gate_closers = []
    pool4b._active_cb_threads = {0: (_InterruptOnAliveThread(), "exp", "tid", None)}  # type: ignore[dict-item]
    pool4b._outstanding_callbacks = []
    pool4b._callback_drain_timeout_s = 1.0
    pool4b.unterminated_worker_slots = ()
    pool4b.closed_with_outstanding_callbacks = False
    with pytest.raises(KeyboardInterrupt, match="interrupt_at_cb_is_alive"):
        pool4b.close()
    assert slot4b_0.shutdown_calls == 1 and slot4b_1.shutdown_calls == 1
    assert slot4b_0.proc.is_alive() is False and slot4b_1.proc.is_alive() is False
    assert pool4b._tmp_dir.cleaned == 1

    # --- 5. P0-5: WallClockWatchdog KeyboardInterrupt at os.getpgid still terminates launched group ---
    import gateaudit.live_sglang as _ls_mod

    class _FakePopenProc28:
        pid = 424242

        def wait(self, timeout: Optional[float] = None) -> int:
            return 0

    kill_pg_calls: List[Tuple[Any, Optional[int]]] = []

    def _fake_popen_28(*_args: Any, **_kwargs: Any) -> _FakePopenProc28:
        return _FakePopenProc28()

    def _interrupt_getpgid(_pid: int) -> int:
        raise KeyboardInterrupt("interrupt_at_getpgid")

    def _fake_kill_pg(proc: Any, *, pgid: Optional[int] = None, **_kwargs: Any) -> bool:
        kill_pg_calls.append((proc, pgid))
        return True

    monkeypatch.setattr(_subproc, "Popen", _fake_popen_28)
    monkeypatch.setattr(_os, "getpgid", _interrupt_getpgid)
    monkeypatch.setattr(_ls_mod, "kill_process_group_verified", _fake_kill_pg)
    wd28 = WallClockWatchdog(max_wall_seconds=10.0, grace_seconds=1.0)
    with pytest.raises(KeyboardInterrupt, match="interrupt_at_getpgid"):
        wd28.run_command(["echo", "hi"])
    monkeypatch.undo()
    assert len(kill_pg_calls) == 1
    assert kill_pg_calls[0][1] == 424242
    assert wd28.last_proc is not None and wd28.last_pgid == 424242 and wd28.last_group_verified_dead is True

    # --- 6. P0-6: Strict bool validation on BOTH real-AppWorld worker paths (`None` and `"false"`) ---
    assert _extract_strict_eval_tgc_pass(_types.SimpleNamespace(success=True)) == 1
    assert _extract_strict_eval_tgc_pass(_types.SimpleNamespace(success=False)) == 0
    for bad_eval in (
        None,
        _types.SimpleNamespace(),
        _types.SimpleNamespace(success=None),
        _types.SimpleNamespace(success="false"),
        _types.SimpleNamespace(success=0),
        _types.SimpleNamespace(success=1),
    ):
        with pytest.raises(RuntimeError, match="Malformed AppWorld evaluator result"):
            _extract_strict_eval_tgc_pass(bad_eval)

    # Exercise BOTH real-AppWorld `_worker_main` paths (`run_episode` AND `eval_and_close_session`)!
    for bad_val in (None, "false"):
        import sys as _sys

        class _FakeBadAppWorld:
            def __init__(self, task_id: str, experiment_name: str, timeout_seconds: Any = None) -> None:
                self.task_id = task_id
                self.experiment_name = experiment_name

            def execute(self, code: str) -> str:
                return "ok"

            def evaluate(self, suppress_errors: bool = True) -> Any:
                return _types.SimpleNamespace(success=bad_val)

            def close(self) -> None:
                pass

        fake_aw_mod = _types.ModuleType("appworld")
        fake_aw_mod.AppWorld = _FakeBadAppWorld  # type: ignore[attr-defined]
        monkeypatch.setitem(_sys.modules, "appworld", fake_aw_mod)
        aw_root_w = tmp_path / f"aw_root_{bad_val}"
        (aw_root_w / "data").mkdir(parents=True, exist_ok=True)
        wk_dir_w = tmp_path / f"wk_{bad_val}"
        wk_dir_w.mkdir(parents=True, exist_ok=True)
        req_q_w: Any = _mp.Queue()
        resp_q_w: Any = _mp.Queue()
        req_q_w.put({"cmd": "run_episode", "req_id": 1, "task_id": "t_bad", "experiment_name": "e1", "actions": ["x=1"]})
        req_q_w.put({"cmd": "open_session", "req_id": 2, "task_id": "t_bad", "experiment_name": "e2"})
        req_q_w.put({"cmd": "step_session", "req_id": 3, "task_id": "t_bad", "experiment_name": "e2", "code": "x=1"})
        req_q_w.put({"cmd": "eval_and_close_session", "req_id": 4, "task_id": "t_bad", "experiment_name": "e2"})
        req_q_w.put({"cmd": "shutdown"})
        _worker_main(req_q_w, resp_q_w, "appworld", str(tmp_path), str(wk_dir_w), str(aw_root_w), 1)
        warmup_msg = resp_q_w.get(timeout=5.0)
        assert warmup_msg["type"] == "boot_warmup"
        rdy = resp_q_w.get(timeout=5.0)
        assert rdy["type"] == "ready"
        ep_out = resp_q_w.get(timeout=5.0)
        assert ep_out["type"] == "episode_result"
        assert ep_out["status"] == "worker_error" and ep_out["tgc_pass"] is None and ep_out["worker_dirty"] is True
        assert "Malformed AppWorld evaluator result" in str(ep_out["error"])
        assert resp_q_w.get(timeout=5.0)["type"] == "session_opened"
        assert resp_q_w.get(timeout=5.0)["type"] == "step_result"
        ev_out = resp_q_w.get(timeout=5.0)
        assert ev_out["type"] == "eval_result"
        assert ev_out["tgc_pass"] is None and ev_out["worker_dirty"] is True
        assert "Malformed AppWorld evaluator result" in str(ev_out["error"])
        monkeypatch.undo()

    # --- 7. P1 #1: Signed baseline gap with direction on live-shaped receipt (metered > breakdown) ---
    live_shaped_raw = {
        "metered_cost": "16.05575584",
        "billed_cost": "0E-8",
        "adjustments": {
            "credits": "-15.95000000",
            "free_storage": "-0.09359099",
            "network_egress_allowance": "-0.01216485",
            "plan_cost": "0E-8",
            "reservation_adjustment": "-0E-8",
        },
        "metered_cost_breakdown": {
            "deployed_apps": "0.02394369",
            "ephemeral_apps": "15.92251450",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216485",
            "volumes": "0.09359099",
        },
    }
    b_pre_live28 = parse_and_validate_modal_billing(
        live_shaped_raw, rates_28, platform_timeout_s=6840,
        now_utc=_dt.datetime(2026, 11, 26, 13, 29, 13, tzinfo=_dt.timezone.utc),
    )
    b_pre_live28["queried_started_utc"] = "2026-11-26T13:29:12Z"
    b_pre_live28["queried_utc"] = "2026-11-26T13:29:13Z"
    b_post_live28, err_live28 = parse_post_run_modal_billing_best_effort(
        summary_obj=live_shaped_raw,
        summary_started_utc="2026-11-26T14:05:00Z",
        summary_queried_utc="2026-11-26T14:05:01Z",
        rates_obj=rates_28,
    )
    assert err_live28 is None and b_post_live28 is not None
    res_live28: Dict[str, Any] = {}
    apply_post_run_billing_compliance(
        res_live28,
        billing_pre=b_pre_live28, billing_post=b_post_live28, billing_error=None,
        observed_cost="0", container_min_cost_usd="0", auth_projected_max_usd="8.9536",
        app_id="ap-live28", run_started_utc="2026-11-26T13:30:00Z", run_finished_utc="2026-11-26T13:35:00Z",
    )
    assert res_live28["billing_metered_delta_exact"] == "0"
    assert res_live28["billing_breakdown_delta_exact"] == "0"
    assert res_live28["billing_pre_baseline_metered_minus_breakdown_exact"] == "0.00354181"
    assert res_live28["billing_pre_baseline_breakdown_minus_metered_exact"] == "-0.00354181"
    assert res_live28["billing_pre_baseline_rounding_gap_exact"] == "-0.00354181"
    assert res_live28["billing_pre_baseline_rounding_gap_direction"] == "metered_exceeds_breakdown"

    # --- 8. P1 #2 (Dim 3): Single-cutoff atomic compaction_events on timeout exit ---
    tok_c28 = MockTestTokenizer()
    h_c3_28 = HarnessConfig(
        name="C3_working_memory_28",
        strategy="working_memory",
        system_prompt="SYS",
        max_steps=6,
        max_context_tokens=4096,
        max_generation_tokens=64,
        compaction_trigger_tokens=10,
        compaction_keep_recent=1,
        max_summarizer_input_tokens=4096,
    )
    t_c28 = TaskDescriptor(task_id="r28_comp_1", family_id="r28_comp", variant_index=1, split="dev", instruction="Solve r28_comp_1")
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig, HarnessContextBuilder, MockTestTokenizer, SummarizerOutput
    sum_entered_28 = _threading.Event()
    sum_release_28 = _threading.Event()
    sum_finished_28 = _threading.Event()

    def _delayed_summarizer_28(sys_prompt: str, task_instr: str, turns: Any) -> SummarizerOutput:
        sum_entered_28.set()
        sum_release_28.wait(timeout=3.0)
        s_txt = "SUMMARY_OK_VALID"
        c_ids = tuple(tok_c28.encode_text(s_txt))
        return SummarizerOutput(
            summary_text=s_txt,
            prompt_tokens=2048,
            completion_tokens=len(c_ids),
            wall_ms=5.0,
            is_mock=True,
            completion_token_ids=c_ids,
        )

    class _MainStub28:
        def __init__(self) -> None:
            self.calls = 0

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], *_a: Any, **_k: Any) -> Any:
            self.calls += 1
            if self.calls <= 2:
                code = "print('s' + 'x' * 80)"
                txt = f"```python\n{code}\n```"
            else:
                code = None
                txt = "TASK_COMPLETE"
            return _types.SimpleNamespace(
                text=txt, assistant_text=txt, action_code=code, prompt_tokens=len(token_ids), completion_tokens=4,
                kv_cached_tokens=0, wall_ms=1.0, simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

    orig_sum_snap_28 = HarnessContextBuilder.summarizer_usage_snapshot
    captured_builders_28: List[HarnessContextBuilder] = []

    def _release_after_snap_28(self_b: HarnessContextBuilder, *a: Any, **kw: Any) -> Dict[str, Any]:
        snap = orig_sum_snap_28(self_b, *a, **kw)
        captured_builders_28.append(self_b)
        # Release the in-flight valid SummarizerOutput IMMEDIATELY AFTER the exit snapshot is frozen,
        # BEFORE BranchExecutionTrace(...) is built, and wait briefly so self_b.compaction_events grows to 1!
        sum_release_28.set()
        deadline_w = _time.monotonic() + 1.0
        while not self_b.compaction_events and _time.monotonic() < deadline_w:
            _time.sleep(0.01)
        if self_b.compaction_events:
            sum_finished_28.set()
        return snap

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_c28:
        monkeypatch.setattr(HarnessContextBuilder, "summarizer_usage_snapshot", _release_after_snap_28)
        tr_c28 = run_single_live_cell(
            pool_c28, 0, t_c28, h_c3_28, tok_c28, _MainStub28(),
            summarizer=_delayed_summarizer_28,
            experiment_prefix="r28_comp",
            step_timeout_s=0.15,
            task_timeout_s=0.40,
        )
        monkeypatch.undo()
        pool_c28.drain_outstanding_callbacks(2.0)

    assert sum_entered_28.is_set() and sum_finished_28.is_set()
    assert len(captured_builders_28) == 1 and len(captured_builders_28[0].compaction_events) == 1
    # Even though builder.compaction_events grew to 1 BEFORE BranchExecutionTrace returned,
    # the single-cutoff frozen trace MUST match 0 completed summaries & 0 compaction_events (zero mixed cutoff)!
    assert tr_c28.summarizer_calls_completed == 0 and tr_c28.summarizer_calls_outstanding == 1
    assert tr_c28.completed_summarizer_prompt_tokens == 0
    assert len(tr_c28.compaction_events) == 0

    # --- 9. P1 #3: Failed Stage E wave preserves completed physical work separately from reveal ledger ---
    t_e0 = TaskDescriptor(task_id="r28_e_1", family_id="r28_e", variant_index=1, split="dev", instruction="Solve r28_e_1")
    t_e1 = TaskDescriptor(task_id="r28_e_2", family_id="r28_e", variant_index=2, split="dev", instruction="Solve r28_e_2")
    h_e0 = HarnessConfig(
        name="E0", strategy="full_history", system_prompt="SYS0",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_e1 = HarnessConfig(
        name="E1", strategy="full_history", system_prompt="SYS1",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64,
    )
    cell0_done_ev = _threading.Event()

    class _PartialFailLLM28:
        def __init__(self, task_id: str = "") -> None:
            self._task_id = task_id

        def scoped_client(self, **kw: Any) -> "_PartialFailLLM28":
            return _PartialFailLLM28(task_id=str(kw.get("task_id") or ""))

        def cancel_active(self) -> None:
            pass

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], rendered_text: str = "", *_a: Any, **kw: Any) -> Any:
            if self._task_id == "r28_e_2" or "r28_e_2" in str(rendered_text):
                cell0_done_ev.wait(timeout=3.0)
                raise RuntimeError("injected_sibling_wave_failure")
            return _types.SimpleNamespace(
                text="TASK_COMPLETE", assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4,
                kv_cached_tokens=0, wall_ms=1.0, simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

    chk_p28 = tmp_path / "stage_e_chk28.jsonl"
    rev_p28 = tmp_path / "stage_e_rev28.json"
    fw_p28 = tmp_path / "stage_e_failed_wave28.jsonl"
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_e28:
        orig_cell_fn = _ls_mod.run_single_live_cell

        def _wrapped_cell_28(*a: Any, **kw: Any) -> Any:
            out = orig_cell_fn(*a, **kw)
            if out.task_id == "r28_e_1":
                cell0_done_ev.set()
            return out

        monkeypatch.setattr(_ls_mod, "run_single_live_cell", _wrapped_cell_28)
        be28 = SGLangAppWorldBackend(
            pool=pool_e28, tokenizer=tok_c28, llm_client=_PartialFailLLM28(),  # type: ignore[arg-type]
            full_harnesses=(h_e0, h_e1), p1_harnesses=(h_e0, h_e1),
            checkpoint_path=chk_p28, reveal_ledger_path=rev_p28, failed_wave_work_path=fw_p28,
        )
        be28.begin_cohort_run("r28_wave_fail", (t_e0, t_e1), expected_num_candidates=2)
        with pytest.raises(RuntimeError, match="injected_sibling_wave_failure"):
            be28.execute_cell_batch((t_e0, t_e1), [(0, 0), (1, 0)])
        monkeypatch.undo()
        # Reveal ledger and scored checkpoint MUST NOT advance on the failed wave!
        assert be28.ordered_reveal_ledger() == ()
        assert not chk_p28.exists()
        assert not rev_p28.exists()
        # Physical work for BOTH completed cell (0, 0) AND started/failed cell (1, 0) MUST be preserved separately
        # (strengthened by S2-R30 P0-4: every started cell preserves completed vs unknown usage)!
        fw_recs = be28.failed_wave_physical_work()
        assert len(fw_recs) == 2
        fw_by_tid = {r["task_id"]: r for r in fw_recs}
        assert set(fw_by_tid.keys()) == {"r28_e_1", "r28_e_2"}
        assert fw_by_tid["r28_e_1"]["logical_reveal_committed"] is False
        assert fw_by_tid["r28_e_1"]["llm_calls_completed"] == 1
        assert fw_by_tid["r28_e_2"]["logical_reveal_committed"] is False
        assert fw_by_tid["r28_e_2"]["llm_calls_issued"] == 1 and fw_by_tid["r28_e_2"]["llm_calls_failed"] == 1
        assert fw_p28.is_file()
        disk_fw = [json.loads(line) for line in fw_p28.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(disk_fw) == 2 and {r["task_id"] for r in disk_fw} == {"r28_e_1", "r28_e_2"}
        assert all(r["logical_reveal_committed"] is False for r in disk_fw)


def test_s2_r29_regressions_persisted_duration_floor_interrupt_close_cb_atomic_stage_e_and_exc_compaction(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    S2-R29 regressions:
      1. P0-1: Persisted container-duration floor & exact `post_commit_container_ns` cannot be
         erased by omitting or lowering timing fields on replay; next Path D admission stays blocked
         until posted compute reconciles the persisted floor.
      2. P0-2: Interrupted `close()` with a paused live callback and open dispatch gate retains the
         callback in BOTH registries, closes its dispatch gate on `finally`, blocks replacement-pool
         reservation until drained, lets a repeated `close()` finish draining, AND keeps shared
         `tmp_dir` cleanup ownership exclusively with whole-pool teardown across all respawn branches.
      3. P0-3: Stage E wave commit consistency across scoring, reveal ledger, reference agreement,
         and physical-work records:
           (3a) Cell-batch checkpoint append `OSError` on cell 2 rolls back partial scored checkpoint,
                keeps 0 ordered reveal waves & 0 reference-checked cells, and preserves both completed
                cells in uncommitted physical-work storage.
           (3b) Full-forked wave sibling failure transfers completed physical branch telemetry into
                failed-wave physical-work storage WITHOUT double-counting zero-generation followers
                and WITHOUT advancing `_ordered_reveal_ledger`.
      4. P1 #2 (Dim 3): Single-cell AND forked exception paths capture and attach serialized
         `compaction_events` under the same locks alongside completed summarizer token totals.
    """
    import datetime as _dt
    import threading as _threading
    import time as _time
    import types as _types
    from decimal import Decimal

    import gateaudit.live_sglang as _ls_mod
    from gateaudit.appworld_pool import (
        IsolatedAppWorldPool,
        PoolUnavailableError,
        _PROCESS_CB_LOCK,
        _PROCESS_OUTSTANDING_CALLBACKS,
        get_unterminated_worker_slots,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig, MockTestTokenizer, SummarizerOutput
    from gateaudit.live_sglang import (
        LLMResponse,
        SGLangAppWorldBackend,
        SGLangHTTPClient,
        run_parallel_forked_cohort,
        run_single_live_cell,
    )
    from gateaudit.runner import TaskDescriptor
    from gateaudit.spend_guard import (
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    auth_a = "d" * 64
    rates_29 = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }

    class _DummyVol29:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

    def _raw_sum_29(used_str: str) -> Dict[str, Any]:
        u_dec = Decimal(used_str)
        return {
            "metered_cost": f"{u_dec:.8f}",
            "billed_cost": "0.00000000",
            "adjustments": {
                "credits": f"-{u_dec:.8f}",
                "plan_cost": "0.00000000",
                "free_storage": "0.00000000",
                "network_egress_allowance": "0.00000000",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": f"{u_dec:.8f}",
                "deployed_apps": "0.00000000",
                "volumes": "0.00000000",
                "network_egress": "0.00000000",
            },
        }

    # --- 1. P0-1: Persisted post_commit_container_ns & container_min_cost_usd_exact survive omitted/lower replay ---
    gr1 = tmp_path / "r29_p01"
    lp1 = gr1 / "ledger.json"
    vol1 = _DummyVol29()
    execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="bootstrap")
    st0 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    pre_used_1 = "20.6262"  # + $0.4202 posted = $21.0464 -> $8.9536 apparent remaining credit!
    raw_pre_1 = _raw_sum_29(pre_used_1)
    t_res1 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
    execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
        attempt_id="pf_r29", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd=str(Decimal("30") - Decimal(pre_used_1)), caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_r29_p01_123456",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T03:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st0["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_1, billing_pre_rates=rates_29,
        now_utc=t_res1,
    )
    execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="claim",
        attempt_id="pf_r29", mode="preflight", max_allocation_minutes=10,
        ticket_token="tok_r29_p01_123456", expected_authority_code_sha256=auth_a,
        modal_app_id="ap-r29-p01", now_utc=t_res1,
    )
    write_volume_terminal_marker(gr1, "pf_r29", {
        "attempt_id": "pf_r29", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:20Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 320_000_000_000, "pre_commit_container_s": 320.0,
        "fatal_error": None, "modal_app_id": "ap-r29-p01",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })

    def _make_ev_29(
        compute_cost: str,
        *,
        post_commit_ns: Optional[int],
        post_q_start: str,
        post_q_end: str,
    ) -> Dict[str, Any]:
        c_dec = Decimal(compute_cost)
        h100_c = c_dec - Decimal("0.0200")
        raw_post = _raw_sum_29(str(Decimal(pre_used_1) + c_dec))
        b_pre = parse_and_validate_modal_billing(raw_pre_1, rates_29, platform_timeout_s=600, now_utc=t_res1)
        b_pre["queried_started_utc"] = "2026-11-25T03:00:00Z"
        b_pre["queried_utc"] = "2026-11-25T03:00:00Z"
        b_post, b_err = parse_post_run_modal_billing_best_effort(
            summary_obj=raw_post,
            summary_started_utc=post_q_start,
            summary_queried_utc=post_q_end,
            rates_obj=rates_29,
        )
        assert b_err is None and b_post is not None
        ev: Dict[str, Any] = {
            "attempt_id": "pf_r29",
            "app_id": "ap-r29-p01",
            "billing_pre": b_pre,
            "billing_post": b_post,
            "billing_error": None,
            "billing_report_rows": [
                {"object_id": "ap-r29-p01", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": str(h100_c)},
                {"object_id": "ap-r29-p01", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.0100"},
                {"object_id": "ap-r29-p01", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.0100"},
            ],
            "billing_report_error": None,
            "run_started_utc": "2026-11-25T03:00:00Z",
            "run_finished_utc": "2026-11-25T03:05:20Z",
            "resource_window_started_utc": "2026-11-25T03:00:00Z",
            "resource_window_finished_utc": "2026-11-25T03:05:20Z",
            "container_min_cost_usd": "0.4189",
        }
        if post_commit_ns is not None:
            ev["post_commit_container_ns"] = post_commit_ns
        return ev

    # Report 1: posts $0.4202 with post_commit_container_ns=322_500_000_000 ($0.4222) -> rejected & persisted!
    ev_r1 = _make_ev_29("0.4202", post_commit_ns=322_500_000_000, post_q_start="2026-11-25T04:01:00Z", post_q_end="2026-11-25T04:01:01Z")
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="pf_r29", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_r1,
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )
    st_r1 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    row_r1 = st_r1["ledger"]["attempts"]["pf_r29"]
    assert row_r1["billing_post_commit_container_ns"] == 322_500_000_000
    assert row_r1["billing_container_min_cost_usd_exact"] == "0.4221525"
    assert Decimal(row_r1["billing_unresolved_allocation_exposure_exact"]) == Decimal("0.0019525")

    # Report 2 (OMITTED post_commit_container_ns) with same $0.4202 -> MUST STILL BE REJECTED!
    ev_r2_omitted = _make_ev_29("0.4202", post_commit_ns=None, post_q_start="2026-11-25T04:02:00Z", post_q_end="2026-11-25T04:02:01Z")
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="pf_r29", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_r2_omitted,
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 5, tzinfo=_dt.timezone.utc),
        )

    # Report 3 (LOWER post_commit_container_ns=300_000_000_000) with same $0.4202 -> MUST STILL BE REJECTED!
    ev_r3_lower = _make_ev_29("0.4202", post_commit_ns=300_000_000_000, post_q_start="2026-11-25T04:03:00Z", post_q_end="2026-11-25T04:03:01Z")
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
            attempt_id="pf_r29", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth_a,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_r3_lower,
            now_utc=_dt.datetime(2026, 11, 25, 4, 3, 5, tzinfo=_dt.timezone.utc),
        )
    st_r3 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    assert st_r3["ledger"]["attempts"]["pf_r29"]["billing_post_commit_container_ns"] == 322_500_000_000
    assert Decimal(st_r3["ledger"]["attempts"]["pf_r29"]["billing_unresolved_allocation_exposure_exact"]) == Decimal("0.0019525")
    # Next $8.9536 Path D reservation against $8.9536 apparent headroom MUST BE REFUSED!
    with pytest.raises(RuntimeError, match="billing HOLD|unresolved|effective remaining free credit"):
        execute_spend_authority_op(
            vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
            attempt_id="pd_r29_blocked", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="8.9536", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_r29_blk_123456",
            expected_authority_code_sha256=auth_a,
            billing_pre_queried_utc="2026-11-25T04:03:10Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st_r3["ledger_state_sha256"],
            billing_pre_raw_summary=_raw_sum_29("21.0464"), billing_pre_rates=rates_29,
            now_utc=_dt.datetime(2026, 11, 25, 4, 3, 15, tzinfo=_dt.timezone.utc),
        )

    # Report 4: posts $0.4222 (omitting post_commit_container_ns) -> reconciles persisted $0.4222 floor & clears!
    ev_r4_ok = _make_ev_29("0.4222", post_commit_ns=None, post_q_start="2026-11-25T04:04:00Z", post_q_end="2026-11-25T04:04:01Z")
    rec_r4 = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reconcile",
        attempt_id="pf_r29", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth_a,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_r4_ok,
        now_utc=_dt.datetime(2026, 11, 25, 4, 4, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_r4["billing_authority_verified"] is True
    assert rec_r4["billing_post_commit_container_ns"] == 322_500_000_000
    assert rec_r4["billing_unresolved_allocation_exposure_exact"] == "0"
    st_r4 = execute_spend_authority_op(vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="status")
    res_r4_adm = execute_spend_authority_op(
        vol=vol1, guard_root=gr1, account_ledger=lp1, authority_sha=auth_a, op="reserve",
        attempt_id="pd_r29_ok", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd="8.9536", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_r29_ok_123456",
        expected_authority_code_sha256=auth_a,
        billing_pre_queried_utc="2026-11-25T04:04:10Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_r4["ledger_state_sha256"],
        billing_pre_raw_summary=_raw_sum_29("21.0464"), billing_pre_rates=rates_29,
        now_utc=_dt.datetime(2026, 11, 25, 4, 4, 15, tzinfo=_dt.timezone.utc),
    )
    assert res_r4_adm["reservation"]["attempt_id"] == "pd_r29_ok"

    # --- 2. P0-2: Interrupted close() with live paused callback + open dispatch gate ---
    gate_closed_ev = _threading.Event()
    cb_started_ev = _threading.Event()
    cb_release_ev = _threading.Event()
    cb_saw_gate_open: List[bool] = []
    cb_cancel_called = _threading.Event()

    def _paused_cb_worker() -> None:
        cb_started_ev.set()
        cb_release_ev.wait(timeout=5.0)
        cb_saw_gate_open.append(not gate_closed_ev.is_set())

    real_cb_t = _threading.Thread(target=_paused_cb_worker, daemon=True)
    real_cb_t.start()
    assert cb_started_ev.wait(timeout=5.0)

    class _FirstAliveInterruptProxy:
        """Wraps a real live Thread; raises KeyboardInterrupt on the very first `is_alive()` call!"""
        def __init__(self, real_t: _threading.Thread) -> None:
            self._t = real_t
            self._tripped = False

        def is_alive(self) -> bool:
            if not self._tripped:
                self._tripped = True
                raise KeyboardInterrupt("interrupt_at_first_cb_alive_poll")
            return self._t.is_alive()

        def join(self, timeout: Optional[float] = None) -> None:
            self._t.join(timeout=timeout)

    class _SpyTmpDir29:
        def __init__(self) -> None:
            self.cleaned = 0

        def cleanup(self) -> None:
            self.cleaned += 1

    class _StubProc29:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.alive = True

        def is_alive(self) -> bool:
            return self.alive

    class _StubSlot29:
        def __init__(self, slot_id: int, pid: int) -> None:
            self.slot_id = slot_id
            self.proc = _StubProc29(pid)
            self.pid = pid
            self.quarantined = False
            self._last_teardown_error: Optional[str] = None
            self._retained_tmp_dir: Any = None
            self._cleanup_tmp_dir_on_prune = False
            self._tmp_dir_owner: Any = None

        def shutdown(self) -> bool:
            self.proc.alive = False
            return True

        def kill(self) -> bool:
            self.proc.alive = False
            return True

    cb_proxy = _FirstAliveInterruptProxy(real_cb_t)
    pool_ic = IsolatedAppWorldPool.__new__(IsolatedAppWorldPool)
    pool_ic._lock = _threading.Lock()
    pool_ic._lifecycle_lock = _threading.RLock()
    pool_ic._closed = False
    pool_ic._tmp_dir = _SpyTmpDir29()
    pool_ic._slots = [_StubSlot29(0, 99201)]  # type: ignore[assignment]
    pool_ic._active_gate_closers = [lambda: gate_closed_ev.set()]
    pool_ic._active_cb_threads = {0: (cb_proxy, "exp_ic", "tid_ic", lambda: cb_cancel_called.set())}  # type: ignore[dict-item]
    pool_ic._outstanding_callbacks = []
    pool_ic._callback_drain_timeout_s = 0.05
    pool_ic.unterminated_worker_slots = ()
    pool_ic.closed_with_outstanding_callbacks = False

    with pytest.raises(KeyboardInterrupt, match="interrupt_at_first_cb_alive_poll"):
        pool_ic.close()

    # Even though KeyboardInterrupt fired at the FIRST `cb_t.is_alive()` check:
    # (a) Dispatch gate MUST ALREADY BE CLOSED on the cleanup path!
    assert gate_closed_ev.is_set(), "Dispatch gate remained open after interrupted close()!"
    # (b) Callback MUST BE RETAINED in BOTH local and process-wide outstanding registries!
    assert any(e[0] is cb_proxy for e in pool_ic._outstanding_callbacks)
    with _PROCESS_CB_LOCK:
        assert any(e[0] is cb_proxy for e in _PROCESS_OUTSTANDING_CALLBACKS)
    # (c) Replacement pool MUST refuse reservation while paused callback is still alive!
    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as repl_pool:
        with pytest.raises(PoolUnavailableError):
            repl_pool._reserve_slot_and_key(0, ("exp_new", "tid_new"))
        # (d) Release callback -> observes closed gate (NO post-close dispatch!), then repeated close() drains it!
        cb_release_ev.set()
        real_cb_t.join(timeout=5.0)
        assert cb_saw_gate_open == [False]
        pool_ic.close()
        assert pool_ic.closed_with_outstanding_callbacks == 0
        # Replacement pool reservation now succeeds!
        s_ok = repl_pool._reserve_slot_and_key(0, ("exp_new", "tid_new"))
        assert s_ok == 0
        repl_pool._release_slot_and_key(s_ok, ("exp_new", "tid_new"))

    # Also verify post-respawn concurrent-close branch keeps shared tmp_dir protected while sibling lives!
    class _PostRespawnSlot29(_StubSlot29):
        def __init__(self, slot_id: int, pid: int, pool_ref: Any) -> None:
            super().__init__(slot_id, pid)
            self._pool_ref = pool_ref

        def respawn(self) -> float:
            # Simulate close() racing in RIGHT after respawn finishes!
            self._pool_ref._closed = True
            return 1.0

        def shutdown(self) -> bool:
            return False

    pool_pr = IsolatedAppWorldPool.__new__(IsolatedAppWorldPool)
    pool_pr._lock = _threading.Lock()
    pool_pr._lifecycle_lock = _threading.RLock()
    pool_pr._closed = False
    pool_pr._tmp_dir = _SpyTmpDir29()
    pool_pr.total_respawn_ms = 0.0
    pr_s0 = _PostRespawnSlot29(0, 99202, pool_pr)
    pr_s1 = _StubSlot29(1, 99203)
    pool_pr._slots = [pr_s0, pr_s1]  # type: ignore[assignment]
    ok_pr, err_pr = pool_pr._safe_respawn_slot(pr_s0)  # type: ignore[arg-type]
    assert ok_pr is False and "concurrent close" in str(err_pr)
    pr_s0.proc.alive = False
    _ = get_unterminated_worker_slots()
    assert pr_s1.proc.is_alive() is True
    assert pool_pr._tmp_dir.cleaned == 0, "Post-respawn single-slot path MUST NOT clean tmp_dir while sibling lives!"
    pr_s1.proc.alive = False
    _ = get_unterminated_worker_slots()

    # --- 3a. P0-3: Cell-batch 2nd checkpoint append OSError -> atomic rollback + separate uncommitted work ---
    tok_29 = MockTestTokenizer()
    t_e1 = TaskDescriptor(task_id="r29_e_1", family_id="r29_e", variant_index=1, split="dev", instruction="Solve r29_e_1")
    t_e2 = TaskDescriptor(task_id="r29_e_2", family_id="r29_e", variant_index=2, split="dev", instruction="Solve r29_e_2")
    h_e0 = HarnessConfig(
        name="E0_29", strategy="full_history", system_prompt="SYS0",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_e1 = HarnessConfig(
        name="E1_29", strategy="full_history", system_prompt="SYS1",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64,
    )

    class _OkLLM29:
        def scoped_client(self, **_kw: Any) -> "_OkLLM29":
            return self

        def cancel_active(self) -> None:
            pass

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], *_a: Any, **_k: Any) -> Any:
            return _types.SimpleNamespace(
                text="TASK_COMPLETE", assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4,
                kv_cached_tokens=0, wall_ms=1.0, simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

    chk_29a = tmp_path / "r29_3a_chk.jsonl"
    rev_29a = tmp_path / "r29_3a_rev.json"
    fw_29a = tmp_path / "r29_3a_fw.jsonl"
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_3a:
        be_3a = SGLangAppWorldBackend(
            pool=pool_3a, tokenizer=tok_29, llm_client=_OkLLM29(),  # type: ignore[arg-type]
            full_harnesses=(h_e0, h_e1), p1_harnesses=(h_e0, h_e1),
            checkpoint_path=chk_29a, reveal_ledger_path=rev_29a, failed_wave_work_path=fw_29a,
            reference_outcomes={(0, 0): 0, (1, 0): 0},
        )
        be_3a.begin_cohort_run("r29_chk_fail", (t_e1, t_e2), expected_num_candidates=2)
        orig_app_chk = be_3a._append_checkpoint
        chk_calls = [0]

        def _fail_second_chk(rec: Mapping[str, Any]) -> None:
            chk_calls[0] += 1
            if chk_calls[0] == 2:
                raise OSError("injected_disk_full_on_second_checkpoint")
            orig_app_chk(rec)

        be_3a._append_checkpoint = _fail_second_chk  # type: ignore[method-assign]
        with pytest.raises(OSError, match="injected_disk_full_on_second_checkpoint"):
            be_3a.execute_cell_batch((t_e1, t_e2), [(0, 0), (1, 0)])
        # Consistent rollback across ALL 4 records:
        assert not chk_29a.exists(), "Partial scored checkpoint MUST be rolled back on wave commit failure!"
        assert be_3a.ordered_reveal_ledger() == ()
        assert not rev_29a.exists()
        assert be_3a.revealed_cell_reference_agreement()["revealed_cells_checked"] == 0
        assert be_3a.revealed_cell_reference_agreement()["all_matched"] is None
        fw_3a = be_3a.failed_wave_physical_work()
        assert len(fw_3a) == 2
        assert all(r["logical_reveal_committed"] is False for r in fw_3a)
        assert fw_29a.is_file() and len(fw_29a.read_text(encoding="utf-8").splitlines()) == 2

    # --- 3b. P0-3: Full-forked wave sibling failure transfers completed physical work without double-counting ---
    h_f0 = HarnessConfig(
        name="F0_29", strategy="full_history", system_prompt="SHARED_SYS",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_f1 = HarnessConfig(
        name="F1_29", strategy="sliding_window", system_prompt="SHARED_SYS",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64, window_turns=2,
    )
    t1_done_ev = _threading.Event()

    class _ForkPartialFailStub29(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_29)

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], rendered_text: str, *a: Any, **kw: Any) -> LLMResponse:
            tid = str(kw.get("task_id") or "")
            if tid == "r29_e_2" or "r29_e_2" in rendered_text:
                t1_done_ev.wait(timeout=3.0)
                raise RuntimeError("injected_forked_sibling_failure")
            t1_done_ev.set()
            return LLMResponse(
                assistant_text="TASK_COMPLETE",
                action_code=None,
                prompt_tokens=len(token_ids),
                completion_tokens=4,
                kv_cached_tokens=0,
                simulated_or_wall_ms=1.0,
                completion_token_ids=(1, 2, 3, 4),
            )

    fw_29b = tmp_path / "r29_3b_fw.jsonl"
    rev_29b = tmp_path / "r29_3b_rev.json"
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_3b:
        be_3b = SGLangAppWorldBackend(
            pool=pool_3b, tokenizer=tok_29, llm_client=_ForkPartialFailStub29(),
            full_harnesses=(h_f0, h_f1), p1_harnesses=(h_f0, h_f1),
            reveal_ledger_path=rev_29b, failed_wave_work_path=fw_29b,
            reference_outcomes={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0},
        )
        be_3b.begin_cohort_run("r29_fork_fail", (t_e1, t_e2), expected_num_candidates=2)
        with pytest.raises(RuntimeError, match="injected_forked_sibling_failure"):
            be_3b.run_full_forked_cohort((t_e1, t_e2), (0, 1), b_cells=4)
        assert be_3b.ordered_reveal_ledger() == ()
        assert be_3b.revealed_cell_reference_agreement()["revealed_cells_checked"] == 0
        fw_3b = be_3b.failed_wave_physical_work()
        # Task 1 completed ONE shared physical generation (leader F0_29; follower F1_29 has 0 generations -> NOT double-counted!)
        t1_fw = [r for r in fw_3b if r["task_id"] == "r29_e_1"]
        assert len(t1_fw) == 1, fw_3b
        assert t1_fw[0]["route"] == "full_forked" and t1_fw[0]["logical_reveal_committed"] is False
        assert t1_fw[0]["llm_calls_completed"] == 1
        assert fw_29b.is_file()

    # --- 4. P1 #2 (Dim 3): Single-cell AND forked exception paths attach serialized compaction_events ---
    h_c3_29 = HarnessConfig(
        name="C3_29_exc",
        strategy="working_memory",
        system_prompt="SYS",
        max_steps=6,
        max_context_tokens=4096,
        max_generation_tokens=64,
        compaction_trigger_tokens=10,
        compaction_keep_recent=1,
        max_summarizer_input_tokens=4096,
    )
    h_c0_29 = HarnessConfig(
        name="C0_29_exc",
        strategy="full_history",
        system_prompt="SYS",
        max_steps=6,
        max_context_tokens=4096,
        max_generation_tokens=64,
    )
    t_exc_29 = TaskDescriptor(task_id="r29_exc_1", family_id="r29_exc", variant_index=1, split="dev", instruction="Solve r29_exc_1")

    def _valid_sum_29(sys_prompt: str, task_instr: str, _turns: Any) -> SummarizerOutput:
        s_txt = "VALID_SUMMARY_29"
        c_ids = tuple(tok_29.encode_text(s_txt))
        return SummarizerOutput(
            summary_text=s_txt,
            prompt_tokens=2048,
            completion_tokens=len(c_ids),
            wall_ms=3.0,
            is_mock=True,
            completion_token_ids=c_ids,
        )

    class _RaiseAfterSummarySingle29:
        def __init__(self) -> None:
            self.calls = 0

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], *_a: Any, **_k: Any) -> Any:
            self.calls += 1
            if self.calls <= 2:
                code = "print('m' * 80)"
                txt = f"```python\n{code}\n```"
                return _types.SimpleNamespace(
                    text=txt, assistant_text=txt, action_code=code, prompt_tokens=len(token_ids),
                    completion_tokens=4, kv_cached_tokens=0, wall_ms=1.0, simulated_or_wall_ms=1.0,
                    completion_token_ids=(1, 2, 3, 4),
                )
            raise RuntimeError("injected_post_compaction_single_error")

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_ex1:
        with pytest.raises(RuntimeError, match="injected_post_compaction_single_error") as ex1_info:
            run_single_live_cell(
                pool_ex1, 0, t_exc_29, h_c3_29, tok_29, _RaiseAfterSummarySingle29(),
                summarizer=_valid_sum_29, experiment_prefix="r29_ex1",
                step_timeout_s=5.0, task_timeout_s=10.0,
            )
    snap_ex1 = getattr(ex1_info.value, "telemetry_snapshot")
    assert snap_ex1["summarizer_calls_completed"] == 1
    assert snap_ex1["compaction_events_count"] == 1
    assert len(snap_ex1["compaction_events"]) == 1
    assert snap_ex1["compaction_events"][0]["prompt_tokens"] == snap_ex1["completed_summarizer_prompt_tokens"] >= 480

    class _RaiseAfterSummaryFork29(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_29)
            self.main_calls = 0
            self.sum_done = False

        def generate_raw_from_token_ids(
            self, token_ids: Tuple[int, ...], *a: Any, **kw: Any
        ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
            s_txt = "FORK_SUMMARY_29"
            c_ids = tuple(tok_29.encode_text(s_txt))
            self.sum_done = True
            return (s_txt, max(480, len(token_ids)), len(c_ids), 0, c_ids, 2.0)

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], rendered_text: str, *a: Any, **kw: Any) -> LLMResponse:
            self.main_calls += 1
            if self.sum_done:
                raise RuntimeError("injected_post_compaction_fork_error")
            code = "print('f' * 80)"
            return LLMResponse(
                assistant_text=f"```python\n{code}\n```",
                action_code=code,
                prompt_tokens=len(token_ids),
                completion_tokens=4,
                kv_cached_tokens=0,
                simulated_or_wall_ms=1.0,
                completion_token_ids=(1, 2, 3, 4),
            )

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_ex2:
        with pytest.raises(RuntimeError, match="injected_post_compaction_fork_error") as ex2_info:
            run_parallel_forked_cohort(
                pool=pool_ex2,
                tasks=[t_exc_29],
                harnesses=[h_c0_29, h_c3_29],
                tokenizer=tok_29,
                llm=_RaiseAfterSummaryFork29(),
                experiment_prefix="r29_ex2",
                step_timeout_s=5.0,
                task_timeout_s=10.0,
            )
    snaps_ex2 = getattr(ex2_info.value, "failed_branch_telemetry", ())
    assert any(
        int(sn.get("summarizer_calls_completed", 0)) == 1
        and int(sn.get("compaction_events_count", 0)) == 1
        and len(sn.get("compaction_events", [])) == 1
        and sn["compaction_events"][0]["prompt_tokens"] == sn["completed_summarizer_prompt_tokens"] >= 480
        for sn in snaps_ex2
    ), snaps_ex2


def test_s2_r30_regressions_container_floor_start_ownership_wave_commit_and_handoff(
    tmp_path: pathlib.Path,
) -> None:
    """
    S2-R30 blind-audit regressions covering ALL 4 P0s + 2 actionable P1s:
      1. P0-1: Higher validated container-duration floor exceeding reservation (e.g. $0.7868 > $0.7854)
         elevates proposed exposure BEFORE computing HOLD, cumulative-cap, and candidate settlement
         so ledger write SUCCEEDS and persists the higher floor & HOLD across initial settlement AND
         finalized replay on BOTH sides of the reservation boundary!
      2. P0-2: Interrupted `Thread.start()` after real callback entry closes dispatch gate and retains
         the live callback in BOTH local & process-wide registries (blocking replacement pools); AND
         independent `run_single_live_cell` seals `ownership_sealed=True` under `tel_lock` + closes
         dispatch gate on exceptional exit so a callback paused in prompt construction emits 0 later calls!
      3. P0-3: Pre-existing 1-line scored checkpoint + 2-cell wave hitting persistent `ENOSPC` rolls
         back in-place via zero-allocation `os.truncate` (exact 1 line restored on disk, 0 new waves,
         2 in-memory uncommitted physical-work receipts); `KeyboardInterrupt` between checkpoint append
         and reveal commit rolls back cleanly; `read_committed_stage_e_checkpoints` strictly slices to
         authoritative `committed_checkpoint_bytes` (even on simulated uncatchable SIGKILL)!
      4. P0-4: Failed-wave physical receipts capture EVERY started/completed cell & branch across
         execution (cell failing after 3 generations, preserving `completed_*` separately from unknown
         outstanding usage), `stat()`/`open()` staging failure, AND forked interval/token reconciliation
         `RuntimeError` (keeping zero-generation follower filter and zero reveal advancement)!
      5. P1 #1: Fork `ThreadPoolExecutor.submit()` enqueueing child and then raising arbitrates
         exactly-once ownership via `handoff_claim`: 1 physical summary -> EXACTLY 1 reported issue!
      6. P1 #2: `ordered_reveal_ledger()` returns deeply immutable tuples; mutating raises `TypeError`
         and cannot alter `revealed_cell_reference_agreement()`.
    """
    import concurrent.futures as _cf
    import datetime as _dt
    from decimal import Decimal
    import errno as _errno
    import threading as _threading
    import types as _types
    from typing import Mapping
    import gateaudit.appworld_pool as _aw_pool_mod
    import gateaudit.live_sglang as _ls_mod
    from gateaudit.appworld_pool import (
        PoolUnavailableError,
        TaskDescriptor,
        _PROCESS_CB_LOCK,
        _PROCESS_OUTSTANDING_CALLBACKS,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig, HarnessContextBuilder, SummarizerOutput
    from gateaudit.live_sglang import (
        RequestTelemetryRecord,
        read_committed_stage_e_checkpoints,
        run_single_live_cell,
    )
    from gateaudit.spend_guard import (
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    class _MockVol30:
        def __init__(self) -> None:
            self.commits = 0
            self.reloads = 0

        def commit(self) -> None:
            self.commits += 1

        def reload(self) -> None:
            self.reloads += 1

    # --- 1. P0-1: Higher validated container-duration floor persisted on BOTH sides of reservation ---
    gr30 = tmp_path / "sg_r30"
    lp30 = gr30 / "account_spend_ledger.json"
    vol30 = _MockVol30()
    auth30 = "b" * 64
    rates_30 = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }

    def _raw_sum_30(used_str: str) -> Dict[str, Any]:
        u_dec = Decimal(used_str)
        return {
            "metered_cost": f"{u_dec:.8f}",
            "billed_cost": "0.00000000",
            "adjustments": {
                "credits": f"-{u_dec:.8f}",
                "plan_cost": "0.00000000",
                "free_storage": "0.00000000",
                "network_egress_allowance": "0.00000000",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": f"{u_dec:.8f}",
                "deployed_apps": "0.00000000",
                "volumes": "0.00000000",
                "network_egress": "0.00000000",
            },
        }

    t0_30 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
    st_boot = execute_spend_authority_op(
        vol=vol30, guard_root=gr30, account_ledger=lp30, authority_sha=auth30, op="bootstrap",
        now_utc=t0_30,
    )

    def _reserve_claim_marker_30(
        attempt_id: str,
        app_id: str,
        pre_used: str,
        start_dt: _dt.datetime,
        marker_ns: int = 320_000_000_000,
    ) -> Tuple[Dict[str, Any], str]:
        st_cur = execute_spend_authority_op(
            vol=vol30, guard_root=gr30, account_ledger=lp30, authority_sha=auth30, op="status",
            now_utc=start_dt,
        )
        raw_pre = _raw_sum_30(pre_used)
        rem_headroom = str(Decimal("30.00") - Decimal(pre_used))
        iso_start = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        execute_spend_authority_op(
            vol=vol30, guard_root=gr30, account_ledger=lp30, authority_sha=auth30, op="reserve",
            attempt_id=attempt_id, mode="preflight", max_allocation_minutes=10,
            remaining_free_credit_usd=rem_headroom, caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token=f"tok_{attempt_id}_123456",
            expected_authority_code_sha256=auth30,
            billing_pre_queried_utc=iso_start, billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st_cur["ledger_state_sha256"],
            billing_pre_raw_summary=raw_pre, billing_pre_rates=rates_30,
            now_utc=start_dt,
        )
        execute_spend_authority_op(
            vol=vol30, guard_root=gr30, account_ledger=lp30, authority_sha=auth30, op="claim",
            attempt_id=attempt_id, ticket_token=f"tok_{attempt_id}_123456",
            mode="preflight", max_allocation_minutes=10, expected_authority_code_sha256=auth30,
            modal_app_id=app_id, now_utc=start_dt,
        )
        end_dt = start_dt + _dt.timedelta(seconds=320)
        iso_end = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        write_volume_terminal_marker(gr30, attempt_id, {
            "version": "gateaudit_terminal_marker_v2",
            "attempt_id": attempt_id, "mode": "preflight", "owner_claimed": True,
            "alloc_start_utc": iso_start, "terminal_utc": iso_end,
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": marker_ns, "pre_commit_container_s": marker_ns / 1e9,
            "fatal_error": None, "modal_app_id": app_id,
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        return raw_pre, iso_start

    def _make_ev_30(
        *,
        attempt_id: str,
        app_id: str,
        raw_pre: Dict[str, Any],
        pre_used: str,
        iso_start: str,
        iso_end: str,
        interval_hour: str,
        compute_cost: str,
        post_commit_ns: Optional[int],
        post_q_start: str,
        post_q_end: str,
        start_dt: _dt.datetime,
    ) -> Dict[str, Any]:
        c_dec = Decimal(compute_cost)
        h100_c = c_dec - Decimal("0.0200")
        raw_post = _raw_sum_30(str(Decimal(pre_used) + c_dec))
        b_pre = parse_and_validate_modal_billing(raw_pre, rates_30, platform_timeout_s=600, now_utc=start_dt)
        b_pre["queried_started_utc"] = iso_start
        b_pre["queried_utc"] = iso_start
        b_post, b_err = parse_post_run_modal_billing_best_effort(
            summary_obj=raw_post,
            summary_started_utc=post_q_start,
            summary_queried_utc=post_q_end,
            rates_obj=rates_30,
        )
        assert b_err is None and b_post is not None
        ev: Dict[str, Any] = {
            "attempt_id": attempt_id,
            "app_id": app_id,
            "billing_pre": b_pre,
            "billing_post": b_post,
            "billing_error": None,
            "billing_report_rows": [
                {"object_id": app_id, "interval_start": interval_hour, "resource": "H100", "cost": str(h100_c)},
                {"object_id": app_id, "interval_start": interval_hour, "resource": "CPU", "cost": "0.0100"},
                {"object_id": app_id, "interval_start": interval_hour, "resource": "Memory", "cost": "0.0100"},
            ],
            "billing_report_error": None,
            "run_started_utc": iso_start,
            "run_finished_utc": iso_end,
            "resource_window_started_utc": iso_start,
            "resource_window_finished_utc": iso_end,
            "container_min_cost_usd": "0.4189",
        }
        if post_commit_ns is not None:
            ev["post_commit_container_ns"] = post_commit_ns
        return ev

    # (1A) Finalized verified preflight ($0.7854) replayed with $0.50 compute + post_commit_container_ns=601e9 ($0.7868 > $0.7854)!
    raw_pre_a, iso_start_a = _reserve_claim_marker_30("pf_r30_a", "ap-r30-a", "10.00", t0_30)
    ev_a_init = _make_ev_30(
        attempt_id="pf_r30_a", app_id="ap-r30-a", raw_pre=raw_pre_a, pre_used="10.00",
        iso_start=iso_start_a, iso_end="2026-11-25T03:05:20Z", interval_hour="2026-11-25T03:00:00",
        compute_cost="0.7854", post_commit_ns=320_000_000_000,
        post_q_start="2026-11-25T04:01:00Z", post_q_end="2026-11-25T04:01:01Z", start_dt=t0_30,
    )
    rec_a1 = execute_spend_authority_op(
        vol=vol30, guard_root=gr30, account_ledger=lp30, authority_sha=auth30, op="reconcile",
        attempt_id="pf_r30_a", requested_status="completed_ok", observed_cost_usd="0.7854",
        expected_authority_code_sha256=auth30,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_a_init,
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_a1["billing_authority_verified"] is True
    assert rec_a1["reconciled_cost_usd"] == 0.7854

    commits_before = vol30.commits
    ev_a_higher_floor = _make_ev_30(
        attempt_id="pf_r30_a", app_id="ap-r30-a", raw_pre=raw_pre_a, pre_used="10.00",
        iso_start=iso_start_a, iso_end="2026-11-25T03:05:20Z", interval_hour="2026-11-25T03:00:00",
        compute_cost="0.5000", post_commit_ns=601_000_000_000,  # floor = ceil(601/3600 * 4.7124) = $0.7868 > $0.7854!
        post_q_start="2026-11-25T04:05:00Z", post_q_end="2026-11-25T04:05:01Z", start_dt=t0_30,
    )
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol30, guard_root=gr30, account_ledger=lp30, authority_sha=auth30, op="reconcile",
            attempt_id="pf_r30_a", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth30,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_a_higher_floor,
            now_utc=_dt.datetime(2026, 11, 25, 4, 5, 5, tzinfo=_dt.timezone.utc),
        )
    # MUST have committed to disk & invalidated stale verified clearance!
    assert vol30.commits > commits_before, "Adverse higher-floor replay MUST commit updated ledger!"
    reloaded_disk_a = json.loads(lp30.read_text(encoding="utf-8"))
    row_a = reloaded_disk_a["attempts"]["pf_r30_a"]
    assert row_a["billing_post_commit_container_ns"] == 601_000_000_000
    assert row_a["billing_container_min_cost_usd_exact"] == "0.786709"
    assert row_a["reconciled_cost_usd"] == 0.7868
    assert Decimal(row_a["reconciled_cost_usd_exact"]) >= Decimal("0.786709")
    assert row_a["billing_authority_verified"] is False
    assert row_a["billing_status"] != "verified_zero_billed_attributed_credit_only"

    # Re-clear pf_r30_a by posting $0.7868 at a newer post-query timestamp so we can test initial settlements!
    ev_a_reclear = _make_ev_30(
        attempt_id="pf_r30_a", app_id="ap-r30-a", raw_pre=raw_pre_a, pre_used="10.00",
        iso_start=iso_start_a, iso_end="2026-11-25T03:05:20Z", interval_hour="2026-11-25T03:00:00",
        compute_cost="0.7868", post_commit_ns=601_000_000_000,
        post_q_start="2026-11-25T04:06:00Z", post_q_end="2026-11-25T04:06:01Z", start_dt=t0_30,
    )
    rec_a2 = execute_spend_authority_op(
        vol=vol30, guard_root=gr30, account_ledger=lp30, authority_sha=auth30, op="reconcile",
        attempt_id="pf_r30_a", requested_status="completed_ok", observed_cost_usd="0.7868",
        expected_authority_code_sha256=auth30,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_a_reclear,
        now_utc=_dt.datetime(2026, 11, 25, 4, 6, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_a2["billing_authority_verified"] is True
    assert rec_a2["reconciled_cost_usd"] == 0.7868

    # (1B) Initial settlement ABOVE reservation boundary ($0.7868 > $0.7854) -> persists floor + HOLD!
    t1_30 = _dt.datetime(2026, 11, 25, 5, 0, 0, tzinfo=_dt.timezone.utc)
    raw_pre_b, iso_start_b = _reserve_claim_marker_30("pf_r30_b", "ap-r30-b", "11.00", t1_30)
    ev_b_above = _make_ev_30(
        attempt_id="pf_r30_b", app_id="ap-r30-b", raw_pre=raw_pre_b, pre_used="11.00",
        iso_start=iso_start_b, iso_end="2026-11-25T05:05:20Z", interval_hour="2026-11-25T05:00:00",
        compute_cost="0.5000", post_commit_ns=601_000_000_000,
        post_q_start="2026-11-25T06:01:00Z", post_q_end="2026-11-25T06:01:01Z", start_dt=t1_30,
    )
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol30, guard_root=gr30, account_ledger=lp30, authority_sha=auth30, op="reconcile",
            attempt_id="pf_r30_b", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth30,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_b_above,
            now_utc=_dt.datetime(2026, 11, 25, 6, 1, 5, tzinfo=_dt.timezone.utc),
        )
    row_b = json.loads(lp30.read_text(encoding="utf-8"))["attempts"]["pf_r30_b"]
    assert row_b["billing_container_min_cost_usd_exact"] == "0.786709"
    assert row_b["reconciled_cost_usd"] == 0.7868
    assert row_b["billing_authority_verified"] is False
    assert row_b["billing_status"] != "verified_zero_billed_attributed_credit_only"

    # (1C) Also verify BELOW reservation boundary ($0.4222 < $0.7854) on a fresh ledger persists floor + HOLD!
    gr30c = tmp_path / "sg_r30c"
    lp30c = gr30c / "account_spend_ledger.json"
    vol30c = _MockVol30()
    execute_spend_authority_op(
        vol=vol30c, guard_root=gr30c, account_ledger=lp30c, authority_sha=auth30, op="bootstrap", now_utc=t0_30,
    )
    st_c0 = execute_spend_authority_op(
        vol=vol30c, guard_root=gr30c, account_ledger=lp30c, authority_sha=auth30, op="status", now_utc=t0_30,
    )
    raw_pre_c = _raw_sum_30("10.00")
    execute_spend_authority_op(
        vol=vol30c, guard_root=gr30c, account_ledger=lp30c, authority_sha=auth30, op="reserve",
        attempt_id="pf_r30_c", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="20.00", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pf_r30_c_123456",
        expected_authority_code_sha256=auth30,
        billing_pre_queried_utc="2026-11-25T03:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_c0["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_c, billing_pre_rates=rates_30, now_utc=t0_30,
    )
    execute_spend_authority_op(
        vol=vol30c, guard_root=gr30c, account_ledger=lp30c, authority_sha=auth30, op="claim",
        attempt_id="pf_r30_c", ticket_token="tok_pf_r30_c_123456",
        mode="preflight", max_allocation_minutes=10, expected_authority_code_sha256=auth30, modal_app_id="ap-r30-c", now_utc=t0_30,
    )
    write_volume_terminal_marker(gr30c, "pf_r30_c", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "pf_r30_c", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:20Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 320_000_000_000, "pre_commit_container_s": 320.0,
        "fatal_error": None, "modal_app_id": "ap-r30-c",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    ev_c_below = _make_ev_30(
        attempt_id="pf_r30_c", app_id="ap-r30-c", raw_pre=raw_pre_c, pre_used="10.00",
        iso_start="2026-11-25T03:00:00Z", iso_end="2026-11-25T03:05:20Z", interval_hour="2026-11-25T03:00:00",
        compute_cost="0.4202", post_commit_ns=322_500_000_000,  # floor = $0.4222 < $0.7854
        post_q_start="2026-11-25T04:01:00Z", post_q_end="2026-11-25T04:01:01Z", start_dt=t0_30,
    )
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol30c, guard_root=gr30c, account_ledger=lp30c, authority_sha=auth30, op="reconcile",
            attempt_id="pf_r30_c", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth30,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_c_below,
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )
    row_c = json.loads(lp30c.read_text(encoding="utf-8"))["attempts"]["pf_r30_c"]
    assert row_c["billing_container_min_cost_usd_exact"] == "0.4221525"
    assert row_c["billing_authority_verified"] is False

    # --- 2A. P0-2: Interrupted `Thread.start()` AFTER real callback entry -> retained + gate closed ---
    cb_entered_2a = _threading.Event()
    cb_release_2a = _threading.Event()
    gate_closed_2a = _threading.Event()
    cb_saw_closed_2a: List[bool] = []
    started_thr_ref: List[_threading.Thread] = []

    class _TimeoutGateObj30:
        def __call__(self) -> None:
            gate_closed_2a.set()

        def close_gate(self) -> None:
            gate_closed_2a.set()

    def _cb_2a(_step_idx: int, _last_out: str, _last_ok: bool) -> Optional[str]:
        cb_entered_2a.set()
        cb_release_2a.wait(timeout=5.0)
        cb_saw_closed_2a.append(gate_closed_2a.is_set())
        return None

    orig_pool_thread = _aw_pool_mod.threading.Thread

    class _InterruptAfterStartThread(orig_pool_thread):  # type: ignore[misc,valid-type]
        def start(self) -> None:
            super().start()
            if getattr(getattr(self, "_target", None), "__name__", "") == "_run_cb":
                started_thr_ref.append(self)
                assert cb_entered_2a.wait(timeout=5.0)
                raise KeyboardInterrupt("interrupt_after_native_thread_entry")

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as pool_2a:
        try:
            _aw_pool_mod.threading.Thread = _InterruptAfterStartThread  # type: ignore[misc]
            with pytest.raises(KeyboardInterrupt, match="interrupt_after_native_thread_entry"):
                pool_2a.run_interactive_session(
                    slot_index=0,
                    task_id="r30_p02_task",
                    experiment_name="r30_p02_exp",
                    step_callback=_cb_2a,
                    max_steps=3,
                    step_timeout_s=5.0,
                    receive_step_status=True,
                    task_timeout_s=10.0,
                    on_callback_timeout=_TimeoutGateObj30(),
                )
        finally:
            _aw_pool_mod.threading.Thread = orig_pool_thread  # type: ignore[misc]

        assert len(started_thr_ref) == 1 and started_thr_ref[0].is_alive()
        assert gate_closed_2a.is_set(), "Dispatch gate MUST be closed when Thread.start() interrupts!"
        assert any(e[0] is started_thr_ref[0] for e in pool_2a._outstanding_callbacks)
        with _PROCESS_CB_LOCK:
            assert any(e[0] is started_thr_ref[0] for e in _PROCESS_OUTSTANDING_CALLBACKS)
        # Replacement pool MUST refuse reservation while live callback is retained!
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as repl_2a:
            with pytest.raises(PoolUnavailableError):
                repl_2a._reserve_slot_and_key(0, ("exp_other_30", "tid_other_30"))
            cb_release_2a.set()
            started_thr_ref[0].join(timeout=5.0)
            assert cb_saw_closed_2a == [True]
            s_ok_2a = repl_2a._reserve_slot_and_key(0, ("exp_other_30", "tid_other_30"))
            repl_2a._release_slot_and_key(s_ok_2a, ("exp_other_30", "tid_other_30"))

    # --- 2B. P0-2: Independent `run_single_live_cell` seals `ownership_sealed=True` on exceptional exit ---
    tok_30 = MockTestTokenizer()
    t_2b = TaskDescriptor(task_id="r30_2b_1", family_id="r30_2b", variant_index=1, split="dev", instruction="Solve 2b")
    h_2b = HarnessConfig(
        name="H2B_30", strategy="full_history", system_prompt="SYS2B",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64,
    )
    prompt_entered_2b = _threading.Event()
    prompt_release_2b = _threading.Event()
    llm_calls_2b = [0]

    class _CountingLLM2B:
        def generate_from_token_ids(self, token_ids: Tuple[int, ...], *_a: Any, **_k: Any) -> Any:
            llm_calls_2b[0] += 1
            return _types.SimpleNamespace(
                text="TASK_COMPLETE", assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4,
                kv_cached_tokens=0, wall_ms=1.0, simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

    orig_build_prompt = HarnessContextBuilder.build_next_prompt

    def _pausing_build_prompt(self_b: HarnessContextBuilder) -> Any:
        if self_b.task_id == "r30_2b_1":
            prompt_entered_2b.set()
            prompt_release_2b.wait(timeout=5.0)
        return orig_build_prompt(self_b)

    cb_2b_thread_box: List[_threading.Thread] = []

    class _FakeExcPool2B:
        outstanding_callback_count = 1

        def run_interactive_session(self, *, step_callback: Any, **_kw: Any) -> Any:
            t_cb = _threading.Thread(target=lambda: step_callback(1, "", True), daemon=True)
            cb_2b_thread_box.append(t_cb)
            t_cb.start()
            assert prompt_entered_2b.wait(timeout=5.0)
            raise RuntimeError("session_exited_while_cb_paused_in_prompt_construction")

    try:
        HarnessContextBuilder.build_next_prompt = _pausing_build_prompt  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="session_exited_while_cb_paused_in_prompt_construction") as exc_2b:
            run_single_live_cell(
                pool=_FakeExcPool2B(),  # type: ignore[arg-type]
                slot_index=0, task=t_2b, harness=h_2b, tokenizer=tok_30, llm=_CountingLLM2B(),  # type: ignore[arg-type]
                experiment_prefix="r30_2b", step_timeout_s=5.0, task_timeout_s=10.0,
            )
        assert getattr(exc_2b.value, "telemetry_snapshot")["llm_calls_issued"] == 0
        prompt_release_2b.set()
        cb_2b_thread_box[0].join(timeout=5.0)
        assert llm_calls_2b[0] == 0, "Paused independent callback MUST emit 0 calls after exceptional exit!"
    finally:
        HarnessContextBuilder.build_next_prompt = orig_build_prompt  # type: ignore[method-assign]

    # --- 3 & 6. P0-3 + P1 #2: Pre-existing 1-line checkpoint + persistent ENOSPC + KI + SIGKILL + immutable ledger ---
    t_31 = TaskDescriptor(task_id="r30_e_1", family_id="r30_e", variant_index=1, split="dev", instruction="Solve r30_e_1")
    t_32 = TaskDescriptor(task_id="r30_e_2", family_id="r30_e", variant_index=2, split="dev", instruction="Solve r30_e_2")
    h_30 = HarnessConfig(
        name="E0_30", strategy="full_history", system_prompt="SYS0",
        max_steps=5, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_31 = HarnessConfig(
        name="E1_30", strategy="full_history", system_prompt="SYS1",
        max_steps=5, max_context_tokens=4096, max_generation_tokens=64,
    )

    class _OkLLM30:
        def scoped_client(self, **_kw: Any) -> "_OkLLM30":
            return self

        def cancel_active(self) -> None:
            pass

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], *_a: Any, **_k: Any) -> Any:
            return _types.SimpleNamespace(
                text="TASK_COMPLETE", assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4,
                kv_cached_tokens=0, wall_ms=1.0, simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

    chk_30 = tmp_path / "r30_chk.jsonl"
    rev_30 = tmp_path / "r30_rev.json"
    fw_30 = tmp_path / "r30_fw.jsonl"
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_30:
        be_30 = SGLangAppWorldBackend(
            pool=pool_30, tokenizer=tok_30, llm_client=_OkLLM30(),  # type: ignore[arg-type]
            full_harnesses=(h_30, h_31), p1_harnesses=(h_30, h_31),
            checkpoint_path=chk_30, reveal_ledger_path=rev_30, failed_wave_work_path=fw_30,
            reference_outcomes={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0},
        )
        be_30.begin_cohort_run("r30_wave_commit", (t_31, t_32), expected_num_candidates=2)
        # Commit Wave 1 (1 cell) -> 1 scored checkpoint line + 1 committed reveal wave!
        be_30.execute_cell_batch((t_31, t_32), [(0, 0)])
        w1_bytes = chk_30.read_bytes()
        assert len(w1_bytes.splitlines()) == 1
        assert len(read_committed_stage_e_checkpoints(chk_30, rev_30)) == 1
        assert be_30.revealed_cell_reference_agreement()["revealed_cells_matched"] == 1

        # P1 #2: ordered_reveal_ledger() is deeply immutable; mutating raises TypeError!
        led_30 = be_30.ordered_reveal_ledger()
        assert isinstance(led_30, tuple) and isinstance(led_30[0], tuple) and isinstance(led_30[0][0], tuple)
        with pytest.raises(TypeError):
            led_30[0][0][2] = 1  # type: ignore[index]
        assert be_30.revealed_cell_reference_agreement()["all_matched"] is True

        # (3A) Wave 2 hits PERSISTENT ENOSPC on 2nd checkpoint append AND on any new file write (.rb / fw)!
        orig_path_open = pathlib.Path.open
        w2_chk_opens = [0]

        def _enospc_open(self_p: pathlib.Path, mode: str = "r", *a: Any, **kw: Any) -> Any:
            if "a" in mode or "w" in mode:
                if self_p == chk_30:
                    w2_chk_opens[0] += 1
                    if w2_chk_opens[0] >= 2:
                        raise OSError(_errno.ENOSPC, "No space left on device")
                elif self_p == fw_30 or self_p.suffix == ".rb":
                    raise OSError(_errno.ENOSPC, "No space left on device")
            return orig_path_open(self_p, mode, *a, **kw)

        try:
            pathlib.Path.open = _enospc_open  # type: ignore[method-assign]
            with pytest.raises(OSError, match="No space left on device"):
                be_30.execute_cell_batch((t_31, t_32), [(0, 1), (1, 0)])
        finally:
            pathlib.Path.open = orig_path_open  # type: ignore[method-assign]

        # Zero-allocation in-place os.truncate restored EXACT Wave-1 bytes (1 line, NOT 2)!
        assert chk_30.read_bytes() == w1_bytes
        assert len(chk_30.read_text(encoding="utf-8").splitlines()) == 1
        assert len(read_committed_stage_e_checkpoints(chk_30, rev_30)) == 1
        assert len(be_30.ordered_reveal_ledger()) == 1
        assert len(be_30.failed_wave_physical_work()) == 2

        # (3B) KeyboardInterrupt right between checkpoint append and reveal publication!
        orig_persist_rev = be_30._persist_reveal_ledger_locked

        def _ki_on_reveal(*_a: Any, **_k: Any) -> None:
            raise KeyboardInterrupt("ki_between_checkpoint_and_reveal")

        try:
            be_30._persist_reveal_ledger_locked = _ki_on_reveal  # type: ignore[method-assign]
            with pytest.raises(KeyboardInterrupt, match="ki_between_checkpoint_and_reveal"):
                be_30.execute_cell_batch((t_31, t_32), [(0, 1), (1, 0)])
        finally:
            be_30._persist_reveal_ledger_locked = orig_persist_rev  # type: ignore[method-assign]

        assert chk_30.read_bytes() == w1_bytes
        assert len(be_30.ordered_reveal_ledger()) == 1
        assert len(be_30.failed_wave_physical_work()) == 4  # +2 cells from KI wave

        # (3C) Simulated uncatchable SIGKILL leaving trailing uncommitted lines past committed_checkpoint_bytes!
        with chk_30.open("a", encoding="utf-8") as fh_sk:
            fh_sk.write(json.dumps({"phase": "full_cell", "task_id": "UNCOMMITTED_SIGKILL"}) + "\n")
        assert len(chk_30.read_text(encoding="utf-8").splitlines()) == 2
        committed_after_sigkill = read_committed_stage_e_checkpoints(chk_30, rev_30)
        assert len(committed_after_sigkill) == 1
        assert committed_after_sigkill[0]["task_id"] == "r30_e_1"
        os.truncate(chk_30, len(w1_bytes))

        # (4B) Checkpoint `stat()` failure AFTER execution still records physical work!
        orig_stat = pathlib.Path.stat

        def _fail_chk_stat(self_p: pathlib.Path, *a: Any, **kw: Any) -> Any:
            if self_p == chk_30:
                raise PermissionError("injected_stat_failure_after_exec")
            return orig_stat(self_p, *a, **kw)

        try:
            pathlib.Path.stat = _fail_chk_stat  # type: ignore[method-assign]
            with pytest.raises(PermissionError, match="injected_stat_failure_after_exec"):
                be_30.execute_cell_batch((t_31, t_32), [(1, 1)])
        finally:
            pathlib.Path.stat = orig_stat  # type: ignore[method-assign]
        assert len(be_30.failed_wave_physical_work()) == 5
        assert len(be_30.ordered_reveal_ledger()) == 1

    # --- 4A. P0-4: Cell route failing after 3 completed generations preserves completed usage separately ---
    class _FailOn4thGenLLM30:
        def __init__(self) -> None:
            self.calls = 0

        def scoped_client(self, **_kw: Any) -> "_FailOn4thGenLLM30":
            return self

        def cancel_active(self) -> None:
            pass

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], *_a: Any, **_k: Any) -> Any:
            self.calls += 1
            if self.calls <= 3:
                code = f"x = {self.calls}"
                txt = f"```python\n{code}\n```"
                return _types.SimpleNamespace(
                    text=txt, assistant_text=txt, action_code=code,
                    prompt_tokens=len(token_ids), completion_tokens=5,
                    kv_cached_tokens=2, wall_ms=1.5, simulated_or_wall_ms=1.5, completion_token_ids=(1, 2, 3, 4, 5),
                )
            raise RuntimeError("injected_fail_on_4th_generation")

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_4a:
        be_4a = SGLangAppWorldBackend(
            pool=pool_4a, tokenizer=tok_30, llm_client=_FailOn4thGenLLM30(),  # type: ignore[arg-type]
            full_harnesses=(h_30, h_31), p1_harnesses=(h_30, h_31),
        )
        be_4a.begin_cohort_run("r30_4a", (t_31,), expected_num_candidates=2)
        with pytest.raises(RuntimeError, match="injected_fail_on_4th_generation"):
            be_4a.execute_cell_batch((t_31,), [(0, 0)])
        assert be_4a.ordered_reveal_ledger() == ()
        fw_4a = be_4a.failed_wave_physical_work()
        assert len(fw_4a) == 1
        assert fw_4a[0]["llm_calls_completed"] == 3
        assert fw_4a[0]["llm_calls_issued"] == 4
        assert fw_4a[0]["llm_calls_failed"] == 1
        assert fw_4a[0]["has_unknown_llm_usage"] is True
        assert fw_4a[0]["prompt_tokens"] is None
        assert fw_4a[0]["completed_prompt_tokens"] > 0
        assert fw_4a[0]["completed_completion_tokens"] == 15

    # --- 4C. P0-4: Fork route interval/token reconciliation RuntimeError transfers physical work (1 leader, 0 follower) ---
    h_f0_30 = HarnessConfig(
        name="F0_30", strategy="full_history", system_prompt="SHARED_SYS_30",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_f1_30 = HarnessConfig(
        name="F1_30", strategy="sliding_window", system_prompt="SHARED_SYS_30",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64, window_turns=2,
    )

    class _BadIntervalForkLLM30(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_30)

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], rendered_text: str, *a: Any, **kw: Any) -> LLMResponse:
            return LLMResponse(
                assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4, kv_cached_tokens=0,
                simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

        def pop_request_intervals(self) -> Tuple[RequestTelemetryRecord, ...]:
            # Return 2 bogus intervals when only 1 shared physical generation ran -> reconciliation RuntimeError!
            rec_bogus = RequestTelemetryRecord(
                t_start_s=0.0, t_end_s=0.1, prompt_tokens=10, completion_tokens=4, cached_tokens=0,
                finish_reason="stop", total_retractions=0,
                arm_tag="", task_id="r30_e_1", branch_name="F0_30", request_kind="main",
            )
            return (rec_bogus, rec_bogus)

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_4c:
        be_4c = SGLangAppWorldBackend(
            pool=pool_4c, tokenizer=tok_30, llm_client=_BadIntervalForkLLM30(),
            full_harnesses=(h_f0_30, h_f1_30), p1_harnesses=(h_f0_30, h_f1_30),
            reference_outcomes={(0, 0): 0, (0, 1): 0},
        )
        be_4c.begin_cohort_run("r30_4c", (t_31,), expected_num_candidates=2)
        with pytest.raises(RuntimeError, match="request-interval reconciliation failed"):
            be_4c.run_full_forked_cohort((t_31,), (0, 1), b_cells=2)
        assert be_4c.ordered_reveal_ledger() == ()
        assert be_4c.revealed_cell_reference_agreement()["revealed_cells_checked"] == 0
        fw_4c = be_4c.failed_wave_physical_work()
        # Shared generation leader recorded ONCE; zero-generation follower mirror filtered out!
        assert len(fw_4c) == 1, fw_4c
        assert fw_4c[0]["route"] == "full_forked"
        assert fw_4c[0]["llm_calls_completed"] == 1
        assert fw_4c[0]["completed_completion_tokens"] == 4

    # --- 5. P1 #1: Fork submit() enqueues child and then raises -> 1 physical summary = EXACTLY 1 reported issue ---
    h_p1_c0 = HarnessConfig(
        name="C0_30_ho", strategy="full_history", system_prompt="SYS_HO",
        max_steps=6, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_p1_c3 = HarnessConfig(
        name="C3_30_ho", strategy="working_memory", system_prompt="SYS_HO",
        max_steps=6, max_context_tokens=4096, max_generation_tokens=64,
        compaction_trigger_tokens=10, compaction_keep_recent=1, max_summarizer_input_tokens=4096,
    )

    class _HandoffSummaryLLM30(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_30)
            self.main_calls = 0

        def generate_raw_from_token_ids(
            self, token_ids: Tuple[int, ...], *a: Any, **kw: Any
        ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
            s_txt = "HANDOFF_SUM_30"
            c_ids = tuple(tok_30.encode_text(s_txt))
            return (s_txt, max(480, len(token_ids)), len(c_ids), 0, c_ids, 2.0)

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], rendered_text: str, *a: Any, **kw: Any) -> LLMResponse:
            self.main_calls += 1
            if self.main_calls <= 2:
                code = "print('z' * 80)"
                return LLMResponse(
                    assistant_text=f"```python\n{code}\n```", action_code=code,
                    prompt_tokens=len(token_ids), completion_tokens=4, kv_cached_tokens=0,
                    simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
                )
            return LLMResponse(
                assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4, kv_cached_tokens=0,
                simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

    orig_tpe = _ls_mod.ThreadPoolExecutor
    submit_count_30 = [0]

    class _EnqueueThenRaiseExecutor(orig_tpe):  # type: ignore[misc,valid-type]
        def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
            submit_count_30[0] += 1
            fut = super().submit(fn, *args, **kwargs)
            if submit_count_30[0] == 2:
                # Child branch WAS genuinely enqueued, then submit() raised!
                raise RuntimeError("injected_submit_raised_after_child_enqueued")
            return fut

    try:
        _ls_mod.ThreadPoolExecutor = _EnqueueThenRaiseExecutor  # type: ignore[misc]
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_ho:
            with pytest.raises(RuntimeError, match="injected_submit_raised_after_child_enqueued") as ho_exc:
                run_parallel_forked_cohort(
                    pool=pool_ho,
                    tasks=[t_31],
                    harnesses=[h_p1_c0, h_p1_c3],
                    tokenizer=tok_30,
                    llm=_HandoffSummaryLLM30(),
                    experiment_prefix="r30_ho",
                    step_timeout_s=5.0,
                    task_timeout_s=10.0,
                )
    finally:
        _ls_mod.ThreadPoolExecutor = orig_tpe  # type: ignore[misc]

    ho_all_snaps = getattr(ho_exc.value, "cohort_branch_telemetry", ()) or getattr(
        ho_exc.value, "failed_branch_telemetry", ()
    )
    total_sum_issued = sum(int(sn.get("summarizer_calls_issued") or 0) for sn in ho_all_snaps)
    total_sum_completed = sum(int(sn.get("summarizer_calls_completed") or 0) for sn in ho_all_snaps)
    assert total_sum_issued == 1, f"Expected EXACTLY 1 reported summarizer issue (never 2!), got {total_sum_issued}: {ho_all_snaps}"
    assert total_sum_completed == 1, f"Expected EXACTLY 1 reported summarizer completion, got {total_sum_completed}: {ho_all_snaps}"


def test_s2_r31_regressions_dup_billing_rows_exact_precision_unknown_start_partial_submit_and_post_rename(
    tmp_path: pathlib.Path,
) -> None:
    """
    S2-R31 blind-audit regressions covering ALL 6 P0s + 1 actionable P1:
      1. P0-1: Duplicate hourly billing report row `(app_id, hour, resource)` retains HOLD and NEVER
         credits repeated rows toward posted compute or reducing unresolved exposure (initial AND
         finalized-HOLD replay!).
      2. P0-2: (A) 601s exact duration cost `$0.786709` vs three 8dp resource charges summing to
         `$0.78670901` verifies cleanly with `unresolved == 0` while preserving 4dp ceiling `0.7868`
         on `reconciled_cost_usd`! (B) 600s preflight exact app cost `$0.7854` with cent-quantized
         workspace credit delta `$0.79` verifies cleanly with `unresolved == 0` (no spurious `$0.0046`)
         while retaining `$0.79` conservatively toward the `$11.50` cumulative cap!
      3. P0-3: Interrupted `Thread.start()` BEFORE Python's `_started.set()` acknowledgement (while
         `is_alive() == False`!) retains an explicit unknown-startup entry through pruning and repeated
         `close()` across ALL registries until completion is acknowledged via `done_ev.is_set()`!
      4. P0-4: Partial batch submission (1st cell completes, 2nd `ex.submit()` raises) preserves:
         - Stage C (`run_parallel_independent_cohort`): cohort telemetry attached on raised exception!
         - Stage D (`_run_path_d_pilot` batch executor): validated Stage D checkpoint preserved!
         - Stage E (`SGLangAppWorldBackend.execute_cell_batch`): uncommitted failed-wave receipt preserved
           without advancing `_ordered_reveal_ledger`!
      5. P0-5: (A) Fork child claims C3 builder carrying 1 completed summary, then `scoped_client()`
         fails BEFORE `run_interactive_session` -> exception preserves `summarizer_calls_completed == 1`!
         (B) Interrupting `pop_request_intervals()` after 1 shared generation `[leader=1, follower=0]`
         attaches cohort telemetry and transfers 1 leader physical receipt to Stage E (0 follower)!
      6. P0-6 + P1 #2: `KeyboardInterrupt` AFTER atomic rename on BOTH Full Wave 2 AND P1 keeps
         committed checkpoint bytes intact, syncs in-memory state to the authoritative disk record,
         and NEVER misclassifies committed cells as failed-wave work; pre-rename interrupt still rolls
         back cleanly; `h100_driver.py` exception handler NEVER overwrites a newer on-disk commit record
         with stale memory; `read_committed_stage_e_checkpoints` strictly requires v2 schema + valid
         64-hex SHA-256 for nonempty prefixes (distinguishing malformed from absent records)!
    """
    import datetime as _dt
    from decimal import Decimal
    import threading as _threading
    import types as _types
    import gateaudit.appworld_pool as _aw_pool_mod
    import gateaudit.live_sglang as _ls_mod
    import scripts.h100_driver as _h100_drv
    from gateaudit.appworld_pool import (
        PoolUnavailableError,
        TaskDescriptor,
        _PROCESS_CB_LOCK,
        _PROCESS_OUTSTANDING_CALLBACKS,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig
    from gateaudit.live_sglang import read_committed_stage_e_checkpoints
    from gateaudit.spend_guard import (
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    class _MockVol31:
        def __init__(self) -> None:
            self.commits = 0
            self.reloads = 0

        def commit(self) -> None:
            self.commits += 1

        def reload(self) -> None:
            self.reloads += 1

    rates_31 = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }
    auth31 = "e" * 64
    t0_31 = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)

    def _raw_sum_31(used_str: str, *, credits_str: Optional[str] = None) -> Dict[str, Any]:
        u_dec = Decimal(used_str)
        c_str = credits_str if credits_str is not None else f"{u_dec:.8f}"
        return {
            "metered_cost": f"{u_dec:.8f}",
            "billed_cost": "0.00000000",
            "adjustments": {
                "credits": f"-{Decimal(c_str):.8f}",
                "plan_cost": "0.00000000",
                "free_storage": "0.00000000",
                "network_egress_allowance": "0.00000000",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": f"{u_dec:.8f}",
                "deployed_apps": "0.00000000",
                "volumes": "0.00000000",
                "network_egress": "0.00000000",
            },
        }

    # --- 1. P0-1: Duplicate hourly billing row retains HOLD and never reduces unresolved exposure ---
    gr_p1 = tmp_path / "sg_r31_p1"
    lp_p1 = gr_p1 / "account_spend_ledger.json"
    vol_p1 = _MockVol31()
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth31, op="bootstrap", now_utc=t0_31,
    )
    st_p1 = execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth31, op="status", now_utc=t0_31,
    )
    raw_pre_p1 = _raw_sum_31("10.00")
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth31, op="reserve",
        attempt_id="pd_r31_dup", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd="20.00", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pd_r31_dup_123456",
        expected_authority_code_sha256=auth31,
        billing_pre_queried_utc="2026-11-25T03:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_p1["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_p1, billing_pre_rates=rates_31, now_utc=t0_31,
    )
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth31, op="claim",
        attempt_id="pd_r31_dup", ticket_token="tok_pd_r31_dup_123456",
        mode="path_d_pilot", max_allocation_minutes=114, expected_authority_code_sha256=auth31,
        modal_app_id="ap-r31-dup", now_utc=t0_31,
    )
    write_volume_terminal_marker(gr_p1, "pd_r31_dup", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "pd_r31_dup", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:10:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 600_000_000_000, "pre_commit_container_s": 600.0,
        "fatal_error": None, "modal_app_id": "ap-r31-dup",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })

    def _ev_p1(rows: List[Dict[str, Any]], q_start: str, q_end: str) -> Dict[str, Any]:
        b_pre = parse_and_validate_modal_billing(raw_pre_p1, rates_31, platform_timeout_s=6840, now_utc=t0_31)
        b_pre["queried_started_utc"] = "2026-11-25T03:00:00Z"
        b_pre["queried_utc"] = "2026-11-25T03:00:00Z"
        b_post, b_err = parse_post_run_modal_billing_best_effort(
            summary_obj=_raw_sum_31("10.90"), summary_started_utc=q_start,
            summary_queried_utc=q_end, rates_obj=rates_31,
        )
        assert b_err is None and b_post is not None
        return {
            "attempt_id": "pd_r31_dup", "app_id": "ap-r31-dup",
            "billing_pre": b_pre, "billing_post": b_post, "billing_error": None,
            "billing_report_rows": rows, "billing_report_error": None,
            "run_started_utc": "2026-11-25T03:00:00Z", "run_finished_utc": "2026-11-25T03:10:00Z",
            "resource_window_started_utc": "2026-11-25T03:00:00Z", "resource_window_finished_utc": "2026-11-25T03:10:00Z",
            "container_min_cost_usd": "0.7854", "post_commit_container_ns": 600_000_000_000,
        }

    base_rows = [
        {"object_id": "ap-r31-dup", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.40"},
        {"object_id": "ap-r31-dup", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.05"},
        {"object_id": "ap-r31-dup", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.05"},
    ]
    with pytest.raises(RuntimeError, match="below minimum allocated duration|posting appears incomplete|unverified"):
        execute_spend_authority_op(
            vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth31, op="reconcile",
            attempt_id="pd_r31_dup", requested_status="completed_ok", observed_cost_usd="8.9536",
            expected_authority_code_sha256=auth31,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=_ev_p1(base_rows, "2026-11-25T04:01:00Z", "2026-11-25T04:01:01Z"),
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )
    row_p1_a = json.loads(lp_p1.read_text(encoding="utf-8"))["attempts"]["pd_r31_dup"]
    assert row_p1_a["billing_authority_verified"] is False
    unres_before_dup = Decimal(row_p1_a["billing_unresolved_allocation_exposure_exact"])
    assert unres_before_dup > Decimal("0.28")

    # Appending an identical copy of the H100 row MUST STILL RETAIN HOLD and NEVER reduce unresolved exposure!
    dup_rows = list(base_rows) + [dict(base_rows[0])]
    with pytest.raises(RuntimeError, match="duplicate/ambiguous hourly billing report|unverified"):
        execute_spend_authority_op(
            vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth31, op="reconcile",
            attempt_id="pd_r31_dup", requested_status="completed_ok", observed_cost_usd="8.9536",
            expected_authority_code_sha256=auth31,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=_ev_p1(dup_rows, "2026-11-25T04:02:00Z", "2026-11-25T04:02:01Z"),
            now_utc=_dt.datetime(2026, 11, 25, 4, 2, 5, tzinfo=_dt.timezone.utc),
        )
    row_p1_b = json.loads(lp_p1.read_text(encoding="utf-8"))["attempts"]["pd_r31_dup"]
    assert row_p1_b["billing_authority_verified"] is False
    assert row_p1_b["billing_status"] != "verified_zero_billed_attributed_credit_only"
    assert Decimal(row_p1_b["billing_unresolved_allocation_exposure_exact"]) >= unres_before_dup

    # --- 2A. P0-2A: 601s exact cost ($0.786709) covered by 8dp resource rows ($0.78670901) -> VERIFIED! ---
    gr_p2a = tmp_path / "sg_r31_p2a"
    lp_p2a = gr_p2a / "account_spend_ledger.json"
    vol_p2a = _MockVol31()
    execute_spend_authority_op(
        vol=vol_p2a, guard_root=gr_p2a, account_ledger=lp_p2a, authority_sha=auth31, op="bootstrap", now_utc=t0_31,
    )
    st_p2a = execute_spend_authority_op(
        vol=vol_p2a, guard_root=gr_p2a, account_ledger=lp_p2a, authority_sha=auth31, op="status", now_utc=t0_31,
    )
    raw_pre_p2a = _raw_sum_31("10.00")
    execute_spend_authority_op(
        vol=vol_p2a, guard_root=gr_p2a, account_ledger=lp_p2a, authority_sha=auth31, op="reserve",
        attempt_id="pf_r31_601", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="20.00", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pf_r31_601_123456",
        expected_authority_code_sha256=auth31,
        billing_pre_queried_utc="2026-11-25T03:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_p2a["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_p2a, billing_pre_rates=rates_31, now_utc=t0_31,
    )
    execute_spend_authority_op(
        vol=vol_p2a, guard_root=gr_p2a, account_ledger=lp_p2a, authority_sha=auth31, op="claim",
        attempt_id="pf_r31_601", ticket_token="tok_pf_r31_601_123456",
        mode="preflight", max_allocation_minutes=10, expected_authority_code_sha256=auth31,
        modal_app_id="ap-r31-601", now_utc=t0_31,
    )
    write_volume_terminal_marker(gr_p2a, "pf_r31_601", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "pf_r31_601", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:10:01Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 601_000_000_000, "pre_commit_container_s": 601.0,
        "fatal_error": None, "modal_app_id": "ap-r31-601",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    b_pre_2a = parse_and_validate_modal_billing(raw_pre_p2a, rates_31, platform_timeout_s=600, now_utc=t0_31)
    b_pre_2a["queried_started_utc"] = "2026-11-25T03:00:00Z"
    b_pre_2a["queried_utc"] = "2026-11-25T03:00:00Z"
    b_post_2a, b_err_2a = parse_post_run_modal_billing_best_effort(
        summary_obj=_raw_sum_31("10.78670901"),
        summary_started_utc="2026-11-25T04:01:00Z", summary_queried_utc="2026-11-25T04:01:01Z",
        rates_obj=rates_31,
    )
    assert b_err_2a is None and b_post_2a is not None
    rec_2a = execute_spend_authority_op(
        vol=vol_p2a, guard_root=gr_p2a, account_ledger=lp_p2a, authority_sha=auth31, op="reconcile",
        attempt_id="pf_r31_601", requested_status="completed_ok", observed_cost_usd="0.78670901",
        expected_authority_code_sha256=auth31,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence={
            "attempt_id": "pf_r31_601", "app_id": "ap-r31-601",
            "billing_pre": b_pre_2a, "billing_post": b_post_2a, "billing_error": None,
            "billing_report_rows": [
                {"object_id": "ap-r31-601", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.65943056"},
                {"object_id": "ap-r31-601", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.06317178"},
                {"object_id": "ap-r31-601", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.06410667"},
            ],
            "billing_report_error": None,
            "run_started_utc": "2026-11-25T03:00:00Z", "run_finished_utc": "2026-11-25T03:10:01Z",
            "resource_window_started_utc": "2026-11-25T03:00:00Z", "resource_window_finished_utc": "2026-11-25T03:10:01Z",
            "container_min_cost_usd": "0.786709", "post_commit_container_ns": 601_000_000_000,
        },
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_2a["billing_authority_verified"] is True
    assert rec_2a["billing_unresolved_allocation_exposure_exact"] == "0"
    assert rec_2a["reconciled_cost_usd"] == 0.7868  # 4dp ceiling still retained!

    # --- 2B. P0-2B: 600s preflight ($0.7854 exact app rows) + $0.79 cent-quantized workspace credit delta -> VERIFIED! ---
    gr_p2b = tmp_path / "sg_r31_p2b"
    lp_p2b = gr_p2b / "account_spend_ledger.json"
    vol_p2b = _MockVol31()
    execute_spend_authority_op(
        vol=vol_p2b, guard_root=gr_p2b, account_ledger=lp_p2b, authority_sha=auth31, op="bootstrap", now_utc=t0_31,
    )
    st_p2b = execute_spend_authority_op(
        vol=vol_p2b, guard_root=gr_p2b, account_ledger=lp_p2b, authority_sha=auth31, op="status", now_utc=t0_31,
    )
    raw_pre_p2b = _raw_sum_31("10.00")
    execute_spend_authority_op(
        vol=vol_p2b, guard_root=gr_p2b, account_ledger=lp_p2b, authority_sha=auth31, op="reserve",
        attempt_id="pf_r31_cent", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="20.00", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pf_r31_cent_123456",
        expected_authority_code_sha256=auth31,
        billing_pre_queried_utc="2026-11-25T03:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_p2b["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_p2b, billing_pre_rates=rates_31, now_utc=t0_31,
    )
    execute_spend_authority_op(
        vol=vol_p2b, guard_root=gr_p2b, account_ledger=lp_p2b, authority_sha=auth31, op="claim",
        attempt_id="pf_r31_cent", ticket_token="tok_pf_r31_cent_123456",
        mode="preflight", max_allocation_minutes=10, expected_authority_code_sha256=auth31,
        modal_app_id="ap-r31-cent", now_utc=t0_31,
    )
    write_volume_terminal_marker(gr_p2b, "pf_r31_cent", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "pf_r31_cent", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:10:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 600_000_000_000, "pre_commit_container_s": 600.0,
        "fatal_error": None, "modal_app_id": "ap-r31-cent",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    b_pre_2b = parse_and_validate_modal_billing(raw_pre_p2b, rates_31, platform_timeout_s=600, now_utc=t0_31)
    b_pre_2b["queried_started_utc"] = "2026-11-25T03:00:00Z"
    b_pre_2b["queried_utc"] = "2026-11-25T03:00:00Z"
    # Post summary has exact metered $10.7854, cent-rounded credits -$10.79 (delta $0.79)!
    b_post_2b, b_err_2b = parse_post_run_modal_billing_best_effort(
        summary_obj=_raw_sum_31("10.7854", credits_str="10.79"),
        summary_started_utc="2026-11-25T04:01:00Z", summary_queried_utc="2026-11-25T04:01:01Z",
        rates_obj=rates_31,
    )
    assert b_err_2b is None and b_post_2b is not None
    rec_2b = execute_spend_authority_op(
        vol=vol_p2b, guard_root=gr_p2b, account_ledger=lp_p2b, authority_sha=auth31, op="reconcile",
        attempt_id="pf_r31_cent", requested_status="completed_ok", observed_cost_usd="0.79",
        expected_authority_code_sha256=auth31,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence={
            "attempt_id": "pf_r31_cent", "app_id": "ap-r31-cent",
            "billing_pre": b_pre_2b, "billing_post": b_post_2b, "billing_error": None,
            "billing_report_rows": [
                {"object_id": "ap-r31-cent", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "0.65833334"},
                {"object_id": "ap-r31-cent", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.06306666"},
                {"object_id": "ap-r31-cent", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.06400000"},
            ],
            "billing_report_error": None,
            "run_started_utc": "2026-11-25T03:00:00Z", "run_finished_utc": "2026-11-25T03:10:00Z",
            "resource_window_started_utc": "2026-11-25T03:00:00Z", "resource_window_finished_utc": "2026-11-25T03:10:00Z",
            "container_min_cost_usd": "0.7854", "post_commit_container_ns": 600_000_000_000,
        },
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_2b["billing_authority_verified"] is True
    assert rec_2b["billing_unresolved_allocation_exposure_exact"] == "0"
    assert rec_2b["reconciled_cost_usd"] == 0.79  # conservative credit delta retained toward $11.50 cap!

    # --- 3. P0-3: Interrupted Thread.start() BEFORE Python `_started.set()` (`is_alive()==False`!) ---
    delay_start_ev = _threading.Event()
    cb_ran_ev = _threading.Event()
    gate_closed_p3 = _threading.Event()
    cb_saw_closed_p3: List[bool] = []
    delayed_thr_box: List[_threading.Thread] = []

    class _GateObj31:
        def __call__(self) -> None:
            gate_closed_p3.set()

        def close_gate(self) -> None:
            gate_closed_p3.set()

    def _cb_p3(_step_idx: int, _last_out: str, _last_ok: bool) -> Optional[str]:
        cb_saw_closed_p3.append(gate_closed_p3.is_set())
        cb_ran_ev.set()
        return None

    orig_pool_thr31 = _aw_pool_mod.threading.Thread

    class _PreAckInterruptThread(orig_pool_thr31):  # type: ignore[misc,valid-type]
        def start(self) -> None:
            if getattr(getattr(self, "_target", None), "__name__", "") == "_run_cb":
                delayed_thr_box.append(self)
                # Spawn a helper that will invoke `super().start()` ONLY AFTER `delay_start_ev` is set,
                # modeling the exact CPython window where OS thread exists but `_started` is NOT set yet
                # so `self.is_alive()` is False when KeyboardInterrupt hits `start()`!
                def _deferred_boot() -> None:
                    delay_start_ev.wait(timeout=5.0)
                    orig_pool_thr31.start(self)

                orig_pool_thr31(target=_deferred_boot, daemon=True).start()
                assert not self.is_alive(), "Pre-ack window requires is_alive()==False at interrupt!"
                raise KeyboardInterrupt("interrupt_before_python_started_ack")
            super().start()

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as pool_p3:
        try:
            _aw_pool_mod.threading.Thread = _PreAckInterruptThread  # type: ignore[misc]
            with pytest.raises(KeyboardInterrupt, match="interrupt_before_python_started_ack"):
                pool_p3.run_interactive_session(
                    slot_index=0, task_id="r31_p03_task", experiment_name="r31_p03_exp",
                    step_callback=_cb_p3, max_steps=3, step_timeout_s=5.0,
                    receive_step_status=True, task_timeout_s=10.0, on_callback_timeout=_GateObj31(),
                )
        finally:
            _aw_pool_mod.threading.Thread = orig_pool_thr31  # type: ignore[misc]

        assert len(delayed_thr_box) == 1
        assert not delayed_thr_box[0].is_alive()
        assert gate_closed_p3.is_set()
        # MUST remain retained in ALL THREE registries even though `is_alive() == False`!
        assert pool_p3.outstanding_callback_count >= 1
        assert any(e[0] is delayed_thr_box[0] for e in pool_p3._outstanding_callbacks)
        with _PROCESS_CB_LOCK:
            assert any(e[0] is delayed_thr_box[0] for e in _PROCESS_OUTSTANDING_CALLBACKS)
        # Replacement pool MUST refuse reservation while unknown-startup entry has not completed!
        with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as repl_p3:
            with pytest.raises(PoolUnavailableError):
                repl_p3._reserve_slot_and_key(0, ("exp_r31_new", "tid_r31_new"))
            # Release delayed thread -> runs `_run_cb`, observes closed gate, acknowledges completion!
            delay_start_ev.set()
            assert cb_ran_ev.wait(timeout=5.0)
            delayed_thr_box[0].join(timeout=5.0)
            assert cb_saw_closed_p3 == [True]
            assert pool_p3.drain_outstanding_callbacks(2.0) == 0
            s_ok_p3 = repl_p3._reserve_slot_and_key(0, ("exp_r31_new", "tid_r31_new"))
            repl_p3._release_slot_and_key(s_ok_p3, ("exp_r31_new", "tid_r31_new"))

    # --- 4. P0-4: Partial batch submission preserves completed 1st cell in Stages C, D, and E ---
    tok_31 = MockTestTokenizer()
    t_41 = TaskDescriptor(task_id="r31_f_1", family_id="r31_f", variant_index=1, split="dev", instruction="Solve r31_f_1")
    t_42 = TaskDescriptor(task_id="r31_f_2", family_id="r31_f", variant_index=2, split="dev", instruction="Solve r31_f_2")
    h_40 = HarnessConfig(
        name="H0_31", strategy="full_history", system_prompt="SYS31_0",
        max_steps=4, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_41 = HarnessConfig(
        name="H1_31", strategy="full_history", system_prompt="SYS31_1",
        max_steps=4, max_context_tokens=4096, max_generation_tokens=64,
    )

    class _OkIndepLLM31(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_31)

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], rendered_text: str, *a: Any, **kw: Any) -> LLMResponse:
            return LLMResponse(
                assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4, kv_cached_tokens=0,
                simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

    orig_tpe_ls = _ls_mod.ThreadPoolExecutor

    def _make_fail_2nd_submit_executor(base_cls: Any) -> Any:
        class _Fail2ndSubmitExec(base_cls):  # type: ignore[misc,valid-type]
            def __init__(self, *a: Any, **kw: Any) -> None:
                super().__init__(*a, **kw)
                self._sub_n = 0

            def submit(self, fn: Any, /, *a: Any, **kw: Any) -> Any:
                self._sub_n += 1
                if self._sub_n == 1:
                    f1 = super().submit(fn, *a, **kw)
                    f1.result(timeout=5.0)  # Wait for 1st cell to COMPLETE before 2nd submit raises!
                    return f1
                raise RuntimeError("injected_second_submit_failure")

        return _Fail2ndSubmitExec

    # (4A) Stage C (`run_parallel_independent_cohort`): preserves 1st completed cell in cohort_cell_telemetry!
    try:
        _ls_mod.ThreadPoolExecutor = _make_fail_2nd_submit_executor(orig_tpe_ls)  # type: ignore[misc]
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_4a:
            with pytest.raises(RuntimeError, match="injected_second_submit_failure") as exc_4a:
                run_parallel_independent_cohort(
                    pool=pool_4a, tasks=[t_41, t_42], harnesses=[h_40, h_41],
                    tokenizer=tok_31, llm=_OkIndepLLM31(), experiment_prefix="r31_4a",
                    step_timeout_s=5.0, task_timeout_s=10.0,
                )
    finally:
        _ls_mod.ThreadPoolExecutor = orig_tpe_ls  # type: ignore[misc]
    snaps_4a = getattr(exc_4a.value, "cohort_cell_telemetry", ())
    assert len(snaps_4a) == 1 and snaps_4a[0]["task_id"] == "r31_f_1" and snaps_4a[0]["llm_calls_completed"] == 1

    # (4B) Stage E (`SGLangAppWorldBackend.execute_cell_batch`): preserves 1st completed cell in failed_wave_physical_work!
    try:
        _ls_mod.ThreadPoolExecutor = _make_fail_2nd_submit_executor(orig_tpe_ls)  # type: ignore[misc]
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_4b:
            be_4b = SGLangAppWorldBackend(
                pool=pool_4b, tokenizer=tok_31, llm_client=_OkIndepLLM31(),
                full_harnesses=(h_40, h_41), p1_harnesses=(h_40, h_41),
            )
            be_4b.begin_cohort_run("r31_4b", (t_41, t_42), expected_num_candidates=2)
            with pytest.raises(RuntimeError, match="injected_second_submit_failure"):
                be_4b.execute_cell_batch((t_41, t_42), [(0, 0), (1, 0)])
            assert be_4b.ordered_reveal_ledger() == ()
            fw_4b = be_4b.failed_wave_physical_work()
            assert len(fw_4b) == 1 and fw_4b[0]["task_id"] == "r31_f_1" and fw_4b[0]["llm_calls_completed"] == 1
    finally:
        _ls_mod.ThreadPoolExecutor = orig_tpe_ls  # type: ignore[misc]

    # (4C) Stage D (`scripts/h100_driver.py` `_run_path_d_pilot` Stage D phase executor): preserves completed 1st checkpoint!
    orig_tpe_drv = _h100_drv.ThreadPoolExecutor
    d_out_31 = tmp_path / "r31_stage_d_partial"

    class _Fail2ndStageDJobExec(orig_tpe_drv):  # type: ignore[misc,valid-type]
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self._job_n = 0

        def submit(self, fn: Any, /, *a: Any, **kw: Any) -> Any:
            if getattr(fn, "__name__", "") == "_job":
                self._job_n += 1
                if self._job_n == 1:
                    f1 = super().submit(fn, *a, **kw)
                    f1.result(timeout=5.0)
                    return f1
                raise RuntimeError("injected_second_stage_d_submit_failure")
            return super().submit(fn, *a, **kw)

    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv_d31:
        try:
            _h100_drv.ThreadPoolExecutor = _Fail2ndStageDJobExec  # type: ignore[misc]
            with pytest.raises(RuntimeError, match="injected_second_stage_d_submit_failure"):
                _run_path_d_pilot(
                    model_dir=tmp_path,
                    appworld_root=tmp_path,
                    sglang_url=srv_d31.base_url,
                    out_dir=d_out_31,
                    num_workers=4,
                    step_timeout_s=5.0,
                    task_timeout_s=15.0,
                    regime="A_same_oracle_deterministic",
                    image_tag="test-local",
                    deadline_epoch=None,
                    anchor_phase1b_dir=None,
                    amendment_id="S2-R1-PATH-D",
                    pool_backend="local_sqlite",
                    use_mock_tokenizer=True,
                )
        finally:
            _h100_drv.ThreadPoolExecutor = orig_tpe_drv  # type: ignore[misc]
    d_p1_ckpt = d_out_31 / "stage_d_p1_cells.jsonl"
    d_full_ckpt = d_out_31 / "stage_d_full_cells.jsonl"
    preserved_d_lines = (
        (d_p1_ckpt.read_text(encoding="utf-8").splitlines() if d_p1_ckpt.is_file() else [])
        + (d_full_ckpt.read_text(encoding="utf-8").splitlines() if d_full_ckpt.is_file() else [])
    )
    assert len(preserved_d_lines) >= 1, "Stage D partial batch submission MUST preserve completed 1st cell checkpoint!"

    # --- 5A. P0-5A: Fork child claims C3 builder then `scoped_client()` fails -> 1 summary preserved! ---
    h_5_c0 = HarnessConfig(
        name="C0_31_f", strategy="full_history", system_prompt="SYS_5F",
        max_steps=6, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_5_c3 = HarnessConfig(
        name="C3_31_f", strategy="working_memory", system_prompt="SYS_5F",
        max_steps=6, max_context_tokens=4096, max_generation_tokens=64,
        compaction_trigger_tokens=10, compaction_keep_recent=1, max_summarizer_input_tokens=4096,
    )

    class _FailChildScopedClientLLM31(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_31)
            self.main_calls = 0
            self.scoped_calls = 0

        def scoped_client(self, **kw: Any) -> Any:
            self.scoped_calls += 1
            if self.scoped_calls == 2:
                # 2nd branch is the forked C3 child AFTER it claimed its builder carrying 1 summary!
                raise RuntimeError("injected_child_scoped_client_failure")
            return super().scoped_client(**kw)

        def generate_raw_from_token_ids(
            self, token_ids: Tuple[int, ...], *a: Any, **kw: Any
        ) -> Tuple[str, int, int, int, Tuple[int, ...], float]:
            s_txt = "CHILD_CLAIM_SUM_31"
            c_ids = tuple(tok_31.encode_text(s_txt))
            return (s_txt, max(480, len(token_ids)), len(c_ids), 0, c_ids, 2.0)

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], rendered_text: str, *a: Any, **kw: Any) -> LLMResponse:
            self.main_calls += 1
            if self.main_calls <= 2:
                code = "print('q' * 80)"
                return LLMResponse(
                    assistant_text=f"```python\n{code}\n```", action_code=code,
                    prompt_tokens=len(token_ids), completion_tokens=4, kv_cached_tokens=0,
                    simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
                )
            return LLMResponse(
                assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4, kv_cached_tokens=0,
                simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_5a:
        with pytest.raises(RuntimeError, match="injected_child_scoped_client_failure") as exc_5a:
            run_parallel_forked_cohort(
                pool=pool_5a, tasks=[t_41], harnesses=[h_5_c0, h_5_c3],
                tokenizer=tok_31, llm=_FailChildScopedClientLLM31(), experiment_prefix="r31_5a",
                step_timeout_s=5.0, task_timeout_s=10.0,
            )
    snaps_5a = getattr(exc_5a.value, "cohort_branch_telemetry", ())
    assert sum(int(sn.get("summarizer_calls_completed") or 0) for sn in snaps_5a) == 1, snaps_5a
    assert sum(int(sn.get("compaction_events_count") or 0) for sn in snaps_5a) == 1, snaps_5a

    # --- 5B. P0-5B: Interrupt `pop_request_intervals()` after [leader=1, follower=0] -> 1 Stage E receipt! ---
    h_5b0 = HarnessConfig(
        name="FB0_31", strategy="full_history", system_prompt="SHARED_5B",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_5b1 = HarnessConfig(
        name="FB1_31", strategy="sliding_window", system_prompt="SHARED_5B",
        max_steps=3, max_context_tokens=4096, max_generation_tokens=64, window_turns=2,
    )

    class _KIPopIntervalsForkLLM31(SGLangHTTPClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:9", tokenizer=tok_31)

        def generate_from_token_ids(self, token_ids: Tuple[int, ...], rendered_text: str, *a: Any, **kw: Any) -> LLMResponse:
            return LLMResponse(
                assistant_text="TASK_COMPLETE", action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=4, kv_cached_tokens=0,
                simulated_or_wall_ms=1.0, completion_token_ids=(1, 2, 3, 4),
            )

        def pop_request_intervals(self) -> Any:
            raise KeyboardInterrupt("ki_during_pop_request_intervals")

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_5b:
        be_5b = SGLangAppWorldBackend(
            pool=pool_5b, tokenizer=tok_31, llm_client=_KIPopIntervalsForkLLM31(),
            full_harnesses=(h_5b0, h_5b1), p1_harnesses=(h_5b0, h_5b1),
        )
        be_5b.begin_cohort_run("r31_5b", (t_41,), expected_num_candidates=2)
        with pytest.raises(KeyboardInterrupt, match="ki_during_pop_request_intervals"):
            be_5b.run_full_forked_cohort((t_41,), (0, 1), b_cells=2)
        assert be_5b.ordered_reveal_ledger() == ()
        fw_5b = be_5b.failed_wave_physical_work()
        assert len(fw_5b) == 1 and fw_5b[0]["llm_calls_completed"] == 1

    # --- 6. P0-6 + P1 #2: Post-rename KeyboardInterrupt on BOTH Full & P1 + strict reader ---
    chk_6 = tmp_path / "r31_p6_chk.jsonl"
    rev_6 = tmp_path / "r31_p6_rev.json"
    fw_6 = tmp_path / "r31_p6_fw.jsonl"
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_6:
        be_6 = SGLangAppWorldBackend(
            pool=pool_6, tokenizer=tok_31, llm_client=_OkIndepLLM31(),
            full_harnesses=(h_40, h_41), p1_harnesses=(h_40, h_41),
            checkpoint_path=chk_6, reveal_ledger_path=rev_6, failed_wave_work_path=fw_6,
            reference_outcomes={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0},
        )
        be_6.begin_cohort_run("r31_post_rename_full", (t_41, t_42), expected_num_candidates=2)
        be_6.execute_cell_batch((t_41, t_42), [(0, 0)])  # Wave 1 committed
        w1_sz = chk_6.stat().st_size

        # Inject KeyboardInterrupt AFTER atomic rename took effect inside `_persist_reveal_ledger_locked`!
        orig_persist_6 = be_6._persist_reveal_ledger_locked

        def _ki_after_rename_full(*a: Any, **kw: Any) -> None:
            orig_persist_6(*a, **kw)
            raise KeyboardInterrupt("ki_after_atomic_rename_full")

        try:
            be_6._persist_reveal_ledger_locked = _ki_after_rename_full  # type: ignore[method-assign]
            with pytest.raises(KeyboardInterrupt, match="ki_after_atomic_rename_full"):
                be_6.execute_cell_batch((t_41, t_42), [(1, 0)])
        finally:
            be_6._persist_reveal_ledger_locked = orig_persist_6  # type: ignore[method-assign]

        # Checkpoint MUST NOT be truncated, disk & memory MUST BOTH show 2 waves, and 0 false failed receipts!
        assert chk_6.stat().st_size > w1_sz
        assert len(be_6.ordered_reveal_ledger()) == 2
        assert len(read_committed_stage_e_checkpoints(chk_6, rev_6)) == 2
        assert len(be_6.failed_wave_physical_work()) == 0

        # P1 post-rename interrupt AND pre-rename interrupt!
        chk_6p = tmp_path / "r31_p6_p1_chk.jsonl"
        rev_6p = tmp_path / "r31_p6_p1_rev.json"
        be_6p = SGLangAppWorldBackend(
            pool=pool_6, tokenizer=tok_31, llm_client=_OkIndepLLM31(),
            full_harnesses=(h_40, h_41), p1_harnesses=(h_40, h_41),
            checkpoint_path=chk_6p, reveal_ledger_path=rev_6p,
        )
        be_6p.begin_cohort_run("r31_post_rename_p1", (t_41,), expected_num_candidates=2)
        orig_persist_6p = be_6p._persist_reveal_ledger_locked

        def _ki_after_rename_p1(*a: Any, **kw: Any) -> None:
            orig_persist_6p(*a, **kw)
            raise KeyboardInterrupt("ki_after_atomic_rename_p1")

        try:
            be_6p._persist_reveal_ledger_locked = _ki_after_rename_p1  # type: ignore[method-assign]
            with pytest.raises(KeyboardInterrupt, match="ki_after_atomic_rename_p1"):
                be_6p.run_p1_proxy((t_41,))
        finally:
            be_6p._persist_reveal_ledger_locked = orig_persist_6p  # type: ignore[method-assign]

        assert chk_6p.is_file() and chk_6p.stat().st_size > 0
        assert len(read_committed_stage_e_checkpoints(chk_6p, rev_6p)) == 2
        assert len(be_6p.failed_wave_physical_work()) == 0

        # P1 pre-rename interrupt MUST roll back checkpoint and record uncommitted physical work!
        chk_6p2 = tmp_path / "r31_p6_p1_pre_chk.jsonl"
        rev_6p2 = tmp_path / "r31_p6_p1_pre_rev.json"
        be_6p2 = SGLangAppWorldBackend(
            pool=pool_6, tokenizer=tok_31, llm_client=_OkIndepLLM31(),
            full_harnesses=(h_40, h_41), p1_harnesses=(h_40, h_41),
            checkpoint_path=chk_6p2, reveal_ledger_path=rev_6p2,
        )
        be_6p2.begin_cohort_run("r31_pre_rename_p1", (t_41,), expected_num_candidates=2)
        be_6p2._persist_reveal_ledger_locked = lambda *_a, **_k: (_ for _ in ()).throw(  # type: ignore[method-assign]
            KeyboardInterrupt("ki_before_atomic_rename_p1")
        )
        with pytest.raises(KeyboardInterrupt, match="ki_before_atomic_rename_p1"):
            be_6p2.run_p1_proxy((t_41,))
        assert not chk_6p2.exists()
        assert read_committed_stage_e_checkpoints(chk_6p2, rev_6p2) == ()
        assert len(be_6p2.failed_wave_physical_work()) == 2

    # P1 #2: Strict `read_committed_stage_e_checkpoints` requires v2 schema + valid 64-hex SHA-256!
    mal_chk = tmp_path / "mal_chk.jsonl"
    mal_chk.write_text('{"task_id": "t1"}\n', encoding="utf-8")
    mal_rev = tmp_path / "mal_rev.json"
    mal_rev.write_text(json.dumps({"committed_checkpoint_bytes": len(mal_chk.read_bytes())}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="schema_version"):
        read_committed_stage_e_checkpoints(mal_chk, mal_rev)
    mal_rev.write_text(
        json.dumps({
            "schema_version": "stage_e_reveal_commit_v2",
            "waves": [],
            "committed_wave_count": 0,
            "p1_committed": False,
            "committed_checkpoint_bytes": len(mal_chk.read_bytes()),
            "committed_checkpoint_sha256": None,
        }),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="64-hex committed_checkpoint_sha256"):
        read_committed_stage_e_checkpoints(mal_chk, mal_rev)
    assert read_committed_stage_e_checkpoints(mal_chk, tmp_path / "absent_rev.json") == ()


def test_s2_r32_regressions_cent_metered_dup_key_unknown_proc_exec_exit_stage_d_e(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    S2-R32 blind-audit closure regressions:
      1. P0-1: Cent-quantized top-level `metered_cost` + `credits` (+$8.96) with exact `ephemeral_apps`
         and 9 unique H100/CPU/Memory rows across 3 occupied UTC hours totaling exact $8.95356 (6,840s)
         clears authority cleanly (`unresolved=0`, `posted=8.95356`) while retaining $8.96 toward the
         $11.50 cumulative cap; an unexplained >$0.01 jump (+$8.97) STILL fails closed!
      2. P1 #1: Duplicate JSON `"cost"` keys ($0.01 and $0.50) in billing report reserve adverse exposure
         ($0.70) while retaining HOLD, keeping posted compute `None`, and keeping unresolved exposure > 0!
      3. P0-2: Interrupted `Process.start()` before `_popen` publication retains slot, queues, and shared
         `tmp_dir`, keeps `slot.kill()`/`shutdown()` returning False, and refuses `slot.respawn()`!
      4. P0-3A: `KeyboardInterrupt` from `ThreadPoolExecutor.__exit__` preserves `cohort_cell_telemetry`,
         `cohort_branch_telemetry`, Stage E `failed_wave_physical_work`, AND Stage D completed checkpoints!
      5. P0-3B: Pre-registration `Thread.start()` raising AFTER 1st worker entered `_run_cell` waits for
         that worker BEFORE disabling `llm._record_request_intervals` and captures its telemetry!
      6. P0-4: Stage D interrupt AFTER `_append_jsonl` wrote a full row reconciles cleanly with EXACTLY
         ONE row (no duplicate!), AND truncates a partial trailing suffix before rewriting!
      7. P0-5: Stage E interrupt AFTER wave append on Full cell & Full forked reconciles idempotently
         (1 wave, 0 duplicate, 0 false failed-wave receipt, exact residency counters), AND `h100_driver`
         never overwrites a valid disk commit from memory!
      8. P0-6: Two-wave Stage E post-rename interrupt + transient `OSError` reading `rev.json` leaves
         BOTH `chk.jsonl` (full Wave-2 bytes!) and `rev.json` untouched (same for P1 & `h100_driver`)!
      9. P1 #2: `read_committed_stage_e_checkpoints` rejects `waves:[null]` and missing `p1_committed`
         BEFORE zero-byte return!
     10. P1 #3: Stage C persists per-arm `stage_c_<fam>_<arm>_receipt.json` immediately on arm completion!
    """
    import datetime as _dt
    from decimal import Decimal
    import subprocess as _subproc
    import threading as _threading
    import time as _time
    import gateaudit.appworld_pool as _awp
    import gateaudit.live_sglang as _ls_mod
    import scripts.h100_driver as _h100_drv
    from gateaudit.appworld_pool import (
        TaskDescriptor,
        _WorkerSlot,
        get_unterminated_worker_slots,
    )
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig
    from gateaudit.live_sglang import (
        RequestTelemetryRecord,
        inspect_stage_e_reveal_commit_record_disk,
        read_committed_stage_e_checkpoints,
        run_parallel_forked_cohort,
        run_parallel_independent_cohort,
    )
    from gateaudit.spend_guard import (
        apply_post_run_billing_compliance,
        compute_spend_guard_code_sha256,
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        query_post_run_modal_billing_report,
        write_volume_terminal_marker,
    )

    class _MockVol32:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

    auth32 = compute_spend_guard_code_sha256()
    rates_32 = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }

    def _raw_sum_32(metered_s: str, eph_s: str, credits_s: str) -> Dict[str, Any]:
        return {
            "metered_cost": metered_s,
            "billed_cost": "0",
            "adjustments": {
                "credits": f"-{credits_s}",
                "plan_cost": "0",
                "free_storage": "0",
                "network_egress_allowance": "0",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": eph_s,
                "deployed_apps": "0",
                "volumes": "0",
                "network_egress": "0",
                "llm_tokens": "0",
            },
        }

    # --- 1. P0-1: Cent-quantized top-level metered_cost (+$8.96) + exact breakdown/app rows ($8.95356) ---
    t0_32 = _dt.datetime(2026, 11, 25, 1, 30, 0, tzinfo=_dt.timezone.utc)
    gr_p1 = tmp_path / "sg_r32_p1"
    lp_p1 = gr_p1 / "account_spend_ledger.json"
    vol_p1 = _MockVol32()
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth32, op="bootstrap", now_utc=t0_32,
    )
    st_p1 = execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth32, op="status", now_utc=t0_32,
    )
    raw_pre_32 = _raw_sum_32("16.01", "16.0137974", "16.01")
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth32, op="reserve",
        attempt_id="pd_r32_cent", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd="13.9862026", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pd_r32_cent_123456",
        expected_authority_code_sha256=auth32,
        billing_pre_queried_utc="2026-11-25T01:30:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_p1["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_32, billing_pre_rates=rates_32, now_utc=t0_32,
    )
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth32, op="claim",
        attempt_id="pd_r32_cent", ticket_token="tok_pd_r32_cent_123456",
        mode="path_d_pilot", max_allocation_minutes=114, expected_authority_code_sha256=auth32,
        modal_app_id="ap-r32-cent", now_utc=t0_32,
    )
    b_pre_32 = parse_and_validate_modal_billing(raw_pre_32, rates_32, platform_timeout_s=6840, now_utc=t0_32)
    b_pre_32["queried_started_utc"] = "2026-11-25T01:30:00Z"
    b_pre_32["queried_utc"] = "2026-11-25T01:30:00Z"
    # Top-level metered + credits both increased by $8.96 while ephemeral_apps increased by exact $8.95356!
    raw_post_32 = _raw_sum_32("24.97", "24.9673574", "24.97")
    b_post_32, b_err_32 = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_32,
        summary_started_utc="2026-11-25T04:01:00Z", summary_queried_utc="2026-11-25T04:01:01Z",
        rates_obj=rates_32,
    )
    assert b_err_32 is None and b_post_32 is not None
    write_volume_terminal_marker(gr_p1, "pd_r32_cent", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "pd_r32_cent", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T01:30:00Z", "terminal_utc": "2026-11-25T03:24:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 6_840_000_000_000, "pre_commit_container_s": 6840.0,
        "fatal_error": None, "modal_app_id": "ap-r32-cent",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    # Exact 6840s split across 3 hours: 1800s + 3600s + 1440s = 6840s; H100=$7.5050, CPU=$0.71896, Mem=$0.7296 -> $8.95356
    rows_9_32 = [
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T01:00:00", "resource": "H100", "cost": "1.97500"},
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T01:00:00", "resource": "CPU", "cost": "0.18920"},
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T01:00:00", "resource": "Memory", "cost": "0.19200"},
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T02:00:00", "resource": "H100", "cost": "3.95000"},
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T02:00:00", "resource": "CPU", "cost": "0.37840"},
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T02:00:00", "resource": "Memory", "cost": "0.38400"},
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T03:00:00", "resource": "H100", "cost": "1.58000"},
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T03:00:00", "resource": "CPU", "cost": "0.15136"},
        {"object_id": "ap-r32-cent", "interval_start": "2026-11-25T03:00:00", "resource": "Memory", "cost": "0.15360"},
    ]
    rec_p1_ok = execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1, account_ledger=lp_p1, authority_sha=auth32, op="reconcile",
        attempt_id="pd_r32_cent", requested_status="completed_ok", observed_cost_usd="8.96",
        expected_authority_code_sha256=auth32,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence={
            "attempt_id": "pd_r32_cent", "app_id": "ap-r32-cent",
            "billing_pre": b_pre_32, "billing_post": b_post_32, "billing_error": None,
            "billing_report_rows": rows_9_32, "billing_report_error": None,
            "run_started_utc": "2026-11-25T01:30:00Z", "run_finished_utc": "2026-11-25T03:24:00Z",
            "resource_window_started_utc": "2026-11-25T01:30:00Z", "resource_window_finished_utc": "2026-11-25T03:24:00Z",
            "container_min_cost_usd": "8.95356", "post_commit_container_ns": 6_840_000_000_000,
        },
        now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_p1_ok["billing_authority_verified"] is True
    assert rec_p1_ok["billing_status"] == "verified_zero_billed_attributed_credit_only"
    assert rec_p1_ok["billing_posted_attributed_cost_exact"] == "8.95356"
    assert rec_p1_ok["billing_unresolved_allocation_exposure_exact"] == "0"
    assert rec_p1_ok["reconciled_cost_usd"] == 8.96  # $8.96 retained for cumulative $11.50 cap!

    # Negative control: > $0.01 unexplained top-level metered jump (+$8.97) MUST still HOLD!
    gr_p1n = tmp_path / "sg_r32_p1n"
    lp_p1n = gr_p1n / "account_spend_ledger.json"
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1n, account_ledger=lp_p1n, authority_sha=auth32, op="bootstrap", now_utc=t0_32,
    )
    st_p1n = execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1n, account_ledger=lp_p1n, authority_sha=auth32, op="status", now_utc=t0_32,
    )
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1n, account_ledger=lp_p1n, authority_sha=auth32, op="reserve",
        attempt_id="pd_r32_over", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd="13.9862026", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pd_r32_over_123456",
        expected_authority_code_sha256=auth32,
        billing_pre_queried_utc="2026-11-25T01:30:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_p1n["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_32, billing_pre_rates=rates_32, now_utc=t0_32,
    )
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_p1n, account_ledger=lp_p1n, authority_sha=auth32, op="claim",
        attempt_id="pd_r32_over", ticket_token="tok_pd_r32_over_123456",
        mode="path_d_pilot", max_allocation_minutes=114, expected_authority_code_sha256=auth32,
        modal_app_id="ap-r32-over", now_utc=t0_32,
    )
    write_volume_terminal_marker(gr_p1n, "pd_r32_over", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "pd_r32_over", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T01:30:00Z", "terminal_utc": "2026-11-25T03:24:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 6_840_000_000_000, "pre_commit_container_s": 6840.0,
        "fatal_error": None, "modal_app_id": "ap-r32-over",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    b_post_over, _ = parse_post_run_modal_billing_best_effort(
        summary_obj=_raw_sum_32("24.98", "24.9673574", "24.98"),
        summary_started_utc="2026-11-25T04:01:00Z", summary_queried_utc="2026-11-25T04:01:01Z",
        rates_obj=rates_32,
    )
    rows_9_over = [dict(r, object_id="ap-r32-over") for r in rows_9_32]
    with pytest.raises(RuntimeError, match="unverified|escalated|does not reconcile"):
        execute_spend_authority_op(
            vol=vol_p1, guard_root=gr_p1n, account_ledger=lp_p1n, authority_sha=auth32, op="reconcile",
            attempt_id="pd_r32_over", requested_status="completed_ok", observed_cost_usd="8.97",
            expected_authority_code_sha256=auth32,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence={
                "attempt_id": "pd_r32_over", "app_id": "ap-r32-over",
                "billing_pre": b_pre_32, "billing_post": b_post_over, "billing_error": None,
                "billing_report_rows": rows_9_over, "billing_report_error": None,
                "run_started_utc": "2026-11-25T01:30:00Z", "run_finished_utc": "2026-11-25T03:24:00Z",
                "resource_window_started_utc": "2026-11-25T01:30:00Z", "resource_window_finished_utc": "2026-11-25T03:24:00Z",
                "container_min_cost_usd": "8.95356", "post_commit_container_ns": 6_840_000_000_000,
            },
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )

    # --- 2. P1 #1: Duplicate JSON `"cost"` keys ($0.01 & $0.50) reserve exposure WITHOUT proving payment ---
    dup_rep_json = (
        '[{"object_id":"ap-r32-dup","interval_start":"2026-11-25T03:00:00","resource":"H100","cost":"0.01","cost":"0.50"},'
        '{"object_id":"ap-r32-dup","interval_start":"2026-11-25T03:00:00","resource":"CPU","cost":"0.10"},'
        '{"object_id":"ap-r32-dup","interval_start":"2026-11-25T03:00:00","resource":"Memory","cost":"0.10"}]'
    )
    monkeypatch.setattr(_subproc, "check_output", lambda *_a, **_kw: dup_rep_json)
    dup_rows_out, dup_rep_err = query_post_run_modal_billing_report(start_date_utc="2026-11-25")
    assert dup_rep_err is not None and "Duplicate JSON key" in dup_rep_err
    assert dup_rows_out is not None and len(dup_rows_out) == 3

    gr_dk = tmp_path / "sg_r32_dk"
    lp_dk = gr_dk / "account_spend_ledger.json"
    t0_dk = _dt.datetime(2026, 11, 25, 3, 0, 0, tzinfo=_dt.timezone.utc)
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_dk, account_ledger=lp_dk, authority_sha=auth32, op="bootstrap", now_utc=t0_dk,
    )
    st_dk = execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_dk, account_ledger=lp_dk, authority_sha=auth32, op="status", now_utc=t0_dk,
    )
    raw_pre_dk = _raw_sum_32("10.00", "10.00", "10.00")
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_dk, account_ledger=lp_dk, authority_sha=auth32, op="reserve",
        attempt_id="pf_r32_dk", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="20.00", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_pf_r32_dk_123456",
        expected_authority_code_sha256=auth32,
        billing_pre_queried_utc="2026-11-25T03:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_dk["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_dk, billing_pre_rates=rates_32, now_utc=t0_dk,
    )
    execute_spend_authority_op(
        vol=vol_p1, guard_root=gr_dk, account_ledger=lp_dk, authority_sha=auth32, op="claim",
        attempt_id="pf_r32_dk", ticket_token="tok_pf_r32_dk_123456",
        mode="preflight", max_allocation_minutes=10, expected_authority_code_sha256=auth32,
        modal_app_id="ap-r32-dup", now_utc=t0_dk,
    )
    write_volume_terminal_marker(gr_dk, "pf_r32_dk", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "pf_r32_dk", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T03:00:00Z", "terminal_utc": "2026-11-25T03:05:00Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 300_000_000_000, "pre_commit_container_s": 300.0,
        "fatal_error": None, "modal_app_id": "ap-r32-dup",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    b_pre_dk = parse_and_validate_modal_billing(raw_pre_dk, rates_32, platform_timeout_s=600, now_utc=t0_dk)
    b_pre_dk["queried_started_utc"] = "2026-11-25T03:00:00Z"
    b_pre_dk["queried_utc"] = "2026-11-25T03:00:00Z"
    b_post_dk, _ = parse_post_run_modal_billing_best_effort(
        summary_obj=_raw_sum_32("10.70", "10.70", "10.70"),
        summary_started_utc="2026-11-25T04:01:00Z", summary_queried_utc="2026-11-25T04:01:01Z",
        rates_obj=rates_32,
    )
    res_dk_loc: Dict[str, Any] = {}
    obs_dk_loc = apply_post_run_billing_compliance(
        res_dk_loc,
        billing_pre=b_pre_dk, billing_post=b_post_dk, billing_error=None,
        observed_cost="0.3927", auth_projected_max_usd="0.7854",
        app_id="ap-r32-dup", run_started_utc="2026-11-25T03:00:00Z", run_finished_utc="2026-11-25T03:05:00Z",
        billing_report_rows=dup_rows_out, billing_report_error=dup_rep_err,
        container_min_cost_usd="0.3927",
    )
    assert res_dk_loc["billing_compliance_passed"] is False
    assert res_dk_loc["billing_report_adverse_exposure_exact"] == "0.7"
    assert res_dk_loc["billing_attributed_app_cost_exact"] is None
    assert res_dk_loc["billing_attributed_qualifying_compute_cost_exact"] is None
    assert obs_dk_loc >= Decimal("0.7854")
    with pytest.raises(RuntimeError, match="Duplicate JSON key|unverified"):
        execute_spend_authority_op(
            vol=vol_p1, guard_root=gr_dk, account_ledger=lp_dk, authority_sha=auth32, op="reconcile",
            attempt_id="pf_r32_dk", requested_status="completed_ok", observed_cost_usd="0.7854",
            expected_authority_code_sha256=auth32,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence={
                "attempt_id": "pf_r32_dk", "app_id": "ap-r32-dup",
                "billing_pre": b_pre_dk, "billing_post": b_post_dk, "billing_error": None,
                "billing_report_rows": dup_rows_out, "billing_report_error": dup_rep_err,
                "run_started_utc": "2026-11-25T03:00:00Z", "run_finished_utc": "2026-11-25T03:05:00Z",
                "resource_window_started_utc": "2026-11-25T03:00:00Z", "resource_window_finished_utc": "2026-11-25T03:05:00Z",
                "container_min_cost_usd": "0.3927", "post_commit_container_ns": 300_000_000_000,
            },
            now_utc=_dt.datetime(2026, 11, 25, 4, 1, 5, tzinfo=_dt.timezone.utc),
        )
    row_dk = json.loads(lp_dk.read_text(encoding="utf-8"))["attempts"]["pf_r32_dk"]
    assert row_dk["billing_authority_verified"] is False
    assert row_dk.get("billing_posted_attributed_cost_exact") is None
    assert Decimal(row_dk["billing_unresolved_allocation_exposure_exact"]) >= Decimal("0.7854")

    # --- 3. P0-2: Interrupted `Process.start()` before `_popen` publication -> outcome unknown! ---
    import multiprocessing as _mp32
    import tempfile as _tf32

    class _FakeUnpublishedProc:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._popen = None
            self.pid = None
            self.native_spawned = False

        def start(self) -> None:
            # Simulate native child creation BEFORE Python publishes `_popen`!
            self.native_spawned = True
            raise KeyboardInterrupt("ki_before_popen_publish")

        def is_alive(self) -> bool:
            return self._popen is not None and bool(getattr(self._popen, "alive", False))

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    class _FakeCtx32:
        def __init__(self) -> None:
            self._real = _mp32.get_context("spawn")
            self.created_procs: List[_FakeUnpublishedProc] = []

        def Queue(self) -> Any:
            return self._real.Queue()

        def Process(self, *a: Any, **kw: Any) -> _FakeUnpublishedProc:
            p = _FakeUnpublishedProc(*a, **kw)
            self.created_procs.append(p)
            return p

    td_p2 = _tf32.TemporaryDirectory(prefix="gateaudit_r32_p2_")
    td_p2_path = pathlib.Path(td_p2.name)
    ctx_p2 = _FakeCtx32()
    slot_p2 = _WorkerSlot(
        0, ctx_p2, "local_sqlite", tmp_path, td_p2_path, None, auto_spawn=False, tmp_dir_owner=td_p2
    )
    try:
        with pytest.raises(KeyboardInterrupt, match="ki_before_popen_publish"):
            slot_p2.spawn()
        assert ctx_p2.created_procs[0].native_spawned is True
        assert slot_p2._start_outcome_unknown is True
        assert slot_p2.quarantined is True
        assert slot_p2.proc is ctx_p2.created_procs[0]
        assert slot_p2.req_q is not None and slot_p2.resp_q is not None
        assert slot_p2.kill() is False
        assert slot_p2.shutdown() is False
        with pytest.raises(RuntimeError, match="death unconfirmed|startup outcome unknown"):
            slot_p2.respawn()
        assert any(s is slot_p2 for s in get_unterminated_worker_slots())
        assert td_p2_path.is_dir()
    finally:
        # Resolve synthetic handle so global registry & temp dir clean up cleanly!
        if slot_p2.proc is not None:
            slot_p2.proc._popen = type("_DeadP", (), {"alive": False})()
            slot_p2.proc.pid = 999998
        slot_p2.kill()
        _ = get_unterminated_worker_slots()
        td_p2.cleanup()

    # Also verify full IsolatedAppWorldPool startup unwind retains slot & shared tmp_dir!
    orig_get_ctx = _awp.mp.get_context
    ctx_p2_pool = _FakeCtx32()
    created_pool_tds: List[pathlib.Path] = []
    orig_td_cls = _awp.tempfile.TemporaryDirectory

    def _track_td(*a: Any, **kw: Any) -> Any:
        td_obj = orig_td_cls(*a, **kw)
        created_pool_tds.append(pathlib.Path(td_obj.name))
        return td_obj

    try:
        monkeypatch.setattr(_awp.mp, "get_context", lambda _m: ctx_p2_pool)
        monkeypatch.setattr(_awp.tempfile, "TemporaryDirectory", _track_td)
        with pytest.raises(KeyboardInterrupt, match="ki_before_popen_publish"):
            IsolatedAppWorldPool(num_workers=1, backend="local_sqlite")
        surv_p2 = [s for s in get_unterminated_worker_slots() if s.proc in ctx_p2_pool.created_procs]
        assert len(surv_p2) == 1
        assert surv_p2[0]._start_outcome_unknown is True
        assert surv_p2[0].req_q is not None and surv_p2[0].resp_q is not None
        assert created_pool_tds and created_pool_tds[-1].is_dir(), "Shared tmp_dir MUST survive unknown-start unwind!"
    finally:
        monkeypatch.setattr(_awp.mp, "get_context", orig_get_ctx)
        monkeypatch.setattr(_awp.tempfile, "TemporaryDirectory", orig_td_cls)
        for p_cl in ctx_p2_pool.created_procs:
            p_cl._popen = type("_DeadP", (), {"alive": False})()
            p_cl.pid = 999997
        for s_cl in list(get_unterminated_worker_slots()):
            if s_cl.proc in ctx_p2_pool.created_procs:
                s_cl.kill()
        _ = get_unterminated_worker_slots()

    # --- 4. P0-3A: `KeyboardInterrupt` from `ThreadPoolExecutor.__exit__` preserves telemetry/receipts ---
    tok_32 = MockTestTokenizer()
    h_32_0 = HarnessConfig(
        name="S0_32", strategy="full_history", system_prompt="SYS_32_0",
        max_steps=4, max_context_tokens=4096, max_generation_tokens=64,
    )
    h_32_1 = HarnessConfig(
        name="S1_32", strategy="full_history", system_prompt="SYS_32_1",
        max_steps=4, max_context_tokens=4096, max_generation_tokens=64,
    )
    t_32_1 = TaskDescriptor("r32_f_1", "r32_f", "dev", 1, "Solve 1")
    t_32_2 = TaskDescriptor("r32_f_2", "r32_f", "dev", 2, "Solve 2")

    class _OkLLM32:
        def __init__(self) -> None:
            self._rec_enabled = False
            self._iv_lock = _threading.Lock()
            self._ivs: List[Any] = []

        def set_record_request_intervals(self, enabled: bool) -> None:
            self._rec_enabled = bool(enabled)

        def pop_request_intervals(self) -> Tuple[Any, ...]:
            with self._iv_lock:
                out = tuple(self._ivs)
                self._ivs.clear()
                return out

        def generate_raw_from_token_ids(self, input_ids: Any, **_k: Any) -> Tuple[Any, ...]:
            out_txt = "TASK_COMPLETE"
            out_ids = tuple(out_txt.encode("utf-8"))
            return out_txt, len(input_ids), len(out_ids), 0, 1.0, out_ids

        def scoped_client(self, **_kw: Any) -> Any:
            parent = self

            class _Sc:
                def __init__(self) -> None:
                    self._cancelled = _threading.Event()
                    self._gate_closed = False

                def close_gate(self) -> None:
                    self._gate_closed = True

                def cancel_active(self) -> None:
                    self._cancelled.set()

                def arm_turn_deadline(self, _d: Optional[float]) -> None:
                    pass

                def make_timeout_callback(self) -> Any:
                    return self.cancel_active

                def generate_from_token_ids(self, token_ids: Tuple[int, ...], **_k: Any) -> LLMResponse:
                    out_txt = "TASK_COMPLETE"
                    out_ids = tuple(out_txt.encode("utf-8"))
                    if parent._rec_enabled:
                        with parent._iv_lock:
                            parent._ivs.append(
                                RequestTelemetryRecord(
                                    t_start_s=0.0, t_end_s=0.001,
                                    prompt_tokens=len(token_ids), completion_tokens=len(out_ids),
                                    cached_tokens=0, finish_reason="stop", total_retractions=0,
                                    arm_tag="r32", task_id="r32", branch_name="b",
                                    request_kind="main",
                                )
                            )
                    return LLMResponse(
                        assistant_text=out_txt,
                        action_code=None,
                        prompt_tokens=len(token_ids),
                        completion_tokens=len(out_ids),
                        kv_cached_tokens=0,
                        simulated_or_wall_ms=1.0,
                        completion_token_ids=out_ids,
                    )

                def generate_raw_from_token_ids(self, input_ids: Any, **_k: Any) -> Tuple[Any, ...]:
                    out_txt = "TASK_COMPLETE"
                    out_ids = tuple(out_txt.encode("utf-8"))
                    return out_txt, len(input_ids), len(out_ids), 0, 1.0, out_ids

            return _Sc()

    orig_tpe_ls32 = _ls_mod.ThreadPoolExecutor

    class _KIRaiseOnExitExec(orig_tpe_ls32):  # type: ignore[misc,valid-type]
        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
            super().__exit__(exc_type, exc_val, exc_tb)
            raise KeyboardInterrupt("ki_from_executor_exit")

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_3a:
        try:
            _ls_mod.ThreadPoolExecutor = _KIRaiseOnExitExec  # type: ignore[misc]
            # (4A) Independent route
            with pytest.raises(KeyboardInterrupt, match="ki_from_executor_exit") as exc_3a_ind:
                run_parallel_independent_cohort(
                    pool=pool_3a, tasks=(t_32_1,), harnesses=(h_32_0, h_32_1), tokenizer=tok_32, llm=_OkLLM32(),
                )
            assert len(getattr(exc_3a_ind.value, "cohort_cell_telemetry", ())) == 2
            # (4B) Forked route
            with pytest.raises(KeyboardInterrupt, match="ki_from_executor_exit") as exc_3a_frk:
                run_parallel_forked_cohort(
                    pool=pool_3a, tasks=(t_32_1,), harnesses=(h_32_0, h_32_1), tokenizer=tok_32, llm=_OkLLM32(),
                )
            assert len(getattr(exc_3a_frk.value, "cohort_branch_telemetry", ())) == 2
            # (4C) Stage E cell route
            be_3a = SGLangAppWorldBackend(
                pool=pool_3a, tokenizer=tok_32, llm_client=_OkLLM32(),
                full_harnesses=(h_32_0, h_32_1), p1_harnesses=(h_32_0, h_32_1),
            )
            be_3a.begin_cohort_run("r32_3a", (t_32_1,), expected_num_candidates=2)
            with pytest.raises(KeyboardInterrupt, match="ki_from_executor_exit"):
                be_3a.execute_cell_batch((t_32_1,), [(0, 0)])
            assert be_3a.ordered_reveal_ledger() == ()
            assert len(be_3a.failed_wave_physical_work()) == 1
        finally:
            _ls_mod.ThreadPoolExecutor = orig_tpe_ls32  # type: ignore[misc]

    # --- 5. P0-3B: Pre-registration `Thread.start()` raises AFTER 1st worker entered `_run_cell`! ---
    worker_entered_ev = _threading.Event()
    release_worker_ev = _threading.Event()
    rec_was_enabled_while_worker_active: List[bool] = []
    worker_finished_before_return: List[bool] = []
    llm_3b = _OkLLM32()

    class _BlockingLLM3B(_OkLLM32):
        def scoped_client(self, **_kw: Any) -> Any:
            parent = self

            class _ScB:
                def close_gate(self) -> None:
                    pass

                def cancel_active(self) -> None:
                    pass

                def arm_turn_deadline(self, _d: Optional[float]) -> None:
                    pass

                def make_timeout_callback(self) -> Any:
                    return self.cancel_active

                def generate_from_token_ids(self, token_ids: Tuple[int, ...], **_k: Any) -> LLMResponse:
                    worker_entered_ev.set()
                    release_worker_ev.wait(timeout=5.0)
                    rec_was_enabled_while_worker_active.append(parent._rec_enabled)
                    out_txt = "TASK_COMPLETE"
                    out_ids = tuple(out_txt.encode("utf-8"))
                    worker_finished_before_return.append(True)
                    return LLMResponse(
                        assistant_text=out_txt,
                        action_code=None,
                        prompt_tokens=len(token_ids),
                        completion_tokens=len(out_ids),
                        kv_cached_tokens=0,
                        simulated_or_wall_ms=1.0,
                        completion_token_ids=out_ids,
                    )

                def generate_raw_from_token_ids(self, input_ids: Any, **_k: Any) -> Tuple[Any, ...]:
                    out_txt = "TASK_COMPLETE"
                    out_ids = tuple(out_txt.encode("utf-8"))
                    return out_txt, len(input_ids), len(out_ids), 0, 1.0, out_ids

            return _ScB()

    llm_3b_inst = _BlockingLLM3B()

    class _PreRegFailExec(orig_tpe_ls32):  # type: ignore[misc,valid-type]
        def submit(self, fn: Any, /, *a: Any, **kw: Any) -> Any:
            # Launch worker in a thread NOT registered in `self._threads` (simulating `Thread.start()`
            # raising AFTER native thread start and BEFORE `self._threads.add(t)`!)
            t_rogue = _threading.Thread(target=fn, args=a, kwargs=kw, daemon=True)
            t_rogue.start()
            assert worker_entered_ev.wait(timeout=5.0)

            def _delayed_release() -> None:
                _time.sleep(0.08)
                release_worker_ev.set()

            _threading.Thread(target=_delayed_release, daemon=True).start()
            raise RuntimeError("pre_registration_thread_start_error")

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_3b:
        try:
            _ls_mod.ThreadPoolExecutor = _PreRegFailExec  # type: ignore[misc]
            with pytest.raises(RuntimeError, match="pre_registration_thread_start_error") as exc_3b:
                run_parallel_independent_cohort(
                    pool=pool_3b, tasks=(t_32_1,), harnesses=(h_32_0, h_32_1), tokenizer=tok_32, llm=llm_3b_inst,
                )
        finally:
            _ls_mod.ThreadPoolExecutor = orig_tpe_ls32  # type: ignore[misc]
    assert worker_finished_before_return == [True], "Controller MUST wait for unregistered started worker before returning!"
    assert rec_was_enabled_while_worker_active == [True], "Recording MUST remain enabled while unregistered worker is active!"
    assert llm_3b_inst._rec_enabled is False
    assert len(getattr(exc_3b.value, "cohort_cell_telemetry", ())) == 1

    # --- 6 & 10. P0-4 (Stage D interrupt AFTER `_append_jsonl` -> 1 exact row!) + P1 #3 (Stage C per-arm receipts!) ---
    orig_append_d = _h100_drv._append_jsonl
    d_out_32 = tmp_path / "r32_stage_d_after_append"
    append_call_n = [0]

    def _ki_after_first_append(path: pathlib.Path, obj: Mapping[str, Any]) -> None:
        orig_append_d(path, obj)
        append_call_n[0] += 1
        if append_call_n[0] == 1:
            raise KeyboardInterrupt("ki_right_after_append_jsonl")

    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv_32:
        try:
            _h100_drv._append_jsonl = _ki_after_first_append  # type: ignore[assignment]
            with pytest.raises(KeyboardInterrupt, match="ki_right_after_append_jsonl"):
                _run_path_d_pilot(
                    model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_32.base_url,
                    out_dir=d_out_32, num_workers=2, step_timeout_s=5.0, task_timeout_s=15.0,
                    regime="A_same_oracle_deterministic", image_tag="test-local",
                    deadline_epoch=None, anchor_phase1b_dir=None, amendment_id="S2-R1-PATH-D",
                    pool_backend="local_sqlite", use_mock_tokenizer=True,
                )
        finally:
            _h100_drv._append_jsonl = orig_append_d  # type: ignore[assignment]

    # P1 #3: Stage C per-arm receipts MUST have been persisted before Stage D!
    stage_c_arm_receipts = sorted(d_out_32.glob("stage_c_*_receipt.json"))
    assert len(stage_c_arm_receipts) == 6, f"Expected 6 Stage C per-arm receipts, got {len(stage_c_arm_receipts)}"
    sample_arm_rec = json.loads(stage_c_arm_receipts[0].read_text(encoding="utf-8"))
    assert "summary" in sample_arm_rec and "request_intervals" in sample_arm_rec

    # P0-4: Exactly ONE row per unique `(task_id, candidate)` in Stage D checkpoint (zero duplicate append!)
    ckpt_files_32 = [p for p in (d_out_32 / "stage_d_p1_cells.jsonl", d_out_32 / "stage_d_full_cells.jsonl") if p.is_file()]
    assert len(ckpt_files_32) >= 1
    for cf_32 in ckpt_files_32:
        raw_lns = [ln for ln in cf_32.read_text(encoding="utf-8").splitlines() if ln.strip()]
        keys_seen = [(json.loads(ln)["task_id"], json.loads(ln)["candidate"]) for ln in raw_lns]
        assert len(keys_seen) == len(set(keys_seen)), f"Duplicate Stage D checkpoint row detected in {cf_32}: {keys_seen}"
        assert len(keys_seen) >= 1

    # P0-4b: Partial trailing suffix left by interrupted `_append_jsonl` MUST be truncated cleanly & rewritten once!
    d_out_32p = tmp_path / "r32_stage_d_partial_suffix"
    partial_fired = [False]

    def _ki_partial_first_append(path: pathlib.Path, obj: Mapping[str, Any]) -> None:
        if not partial_fired[0]:
            partial_fired[0] = True
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh_p:
                fh_p.write('{"truncated_partial": true')
                fh_p.flush()
            raise KeyboardInterrupt("ki_mid_append_partial_suffix")
        orig_append_d(path, obj)

    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv_32p:
        try:
            _h100_drv._append_jsonl = _ki_partial_first_append  # type: ignore[assignment]
            with pytest.raises(KeyboardInterrupt, match="ki_mid_append_partial_suffix"):
                _run_path_d_pilot(
                    model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_32p.base_url,
                    out_dir=d_out_32p, num_workers=2, step_timeout_s=5.0, task_timeout_s=15.0,
                    regime="A_same_oracle_deterministic", image_tag="test-local",
                    deadline_epoch=None, anchor_phase1b_dir=None, amendment_id="S2-R1-PATH-D",
                    pool_backend="local_sqlite", use_mock_tokenizer=True,
                )
        finally:
            _h100_drv._append_jsonl = orig_append_d  # type: ignore[assignment]
    ckpt_files_32p = [p for p in (d_out_32p / "stage_d_p1_cells.jsonl", d_out_32p / "stage_d_full_cells.jsonl") if p.is_file()]
    assert len(ckpt_files_32p) >= 1
    for cf_32p in ckpt_files_32p:
        raw_lns_p = [ln for ln in cf_32p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(raw_lns_p) >= 1
        for ln_p in raw_lns_p:
            obj_p = json.loads(ln_p)  # MUST parse cleanly (no truncated partial prefix!)
            assert "task_id" in obj_p and "candidate" in obj_p

    # --- 7 & 8. P0-5 (idempotent Stage E cell & forked waves) + P0-6 (3-state indeterminate disk protection) ---
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_56:
        # (7A) P0-5 Full cell: interrupt AFTER `_ordered_reveal_ledger` updated inside `_apply_cell_wave_in_memory_locked`
        chk_5a = tmp_path / "r32_p5_cell.jsonl"
        rev_5a = tmp_path / "r32_p5_cell_rev.json"
        be_5a = SGLangAppWorldBackend(
            pool=pool_56, tokenizer=tok_32, llm_client=_OkLLM32(),
            full_harnesses=(h_32_0, h_32_1), p1_harnesses=(h_32_0, h_32_1),
            checkpoint_path=chk_5a, reveal_ledger_path=rev_5a,
        )
        be_5a.begin_cohort_run("r32_p5_cell", (t_32_1,), expected_num_candidates=2)

        class _FailOnceTraceList(list):
            def __init__(self) -> None:
                super().__init__()
                self.failed = False

            def append(self, item: Any) -> None:
                if not self.failed:
                    self.failed = True
                    raise KeyboardInterrupt("ki_after_wave_set_before_trace_append")
                super().append(item)

        be_5a._trace_events = _FailOnceTraceList()
        with pytest.raises(KeyboardInterrupt, match="ki_after_wave_set_before_trace_append"):
            be_5a.execute_cell_batch((t_32_1,), [(0, 0), (0, 1)])
        assert len(be_5a.ordered_reveal_ledger()) == 1, "MUST NOT duplicate committed wave in memory!"
        assert len(read_committed_stage_e_checkpoints(chk_5a, rev_5a)) == 2
        assert len(be_5a.failed_wave_physical_work()) == 0

        # (7B) P0-5 Full forked: interrupt AFTER atomic rename & wave update -> 1 wave, 0 failed receipts!
        rev_5b = tmp_path / "r32_p5_fork_rev.json"
        be_5b = SGLangAppWorldBackend(
            pool=pool_56, tokenizer=tok_32, llm_client=_OkLLM32(),
            full_harnesses=(h_32_0, h_32_1), p1_harnesses=(h_32_0, h_32_1),
            reveal_ledger_path=rev_5b,
        )
        be_5b.begin_cohort_run("r32_p5_fork", (t_32_1,), expected_num_candidates=2)
        orig_p_5b = be_5b._persist_reveal_ledger_locked

        def _ki_after_fork_rename(*a: Any, **kw: Any) -> None:
            orig_p_5b(*a, **kw)
            # Also simulate `_ordered_reveal_ledger` already advanced before interrupt!
            if "waves_override" in kw and kw["waves_override"] is not None:
                be_5b._ordered_reveal_ledger = list(kw["waves_override"])
            raise KeyboardInterrupt("ki_after_fork_wave_append")

        be_5b._persist_reveal_ledger_locked = _ki_after_fork_rename  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt, match="ki_after_fork_wave_append"):
            be_5b.run_full_forked_cohort((t_32_1,), tie_ranks=(0, 1), b_cells=2)
        assert len(be_5b.ordered_reveal_ledger()) == 1
        assert len(be_5b.failed_wave_physical_work()) == 0, "Committed forked wave MUST NOT produce failed-work receipt!"

        # (8) P0-6: Two-wave Stage E post-rename interrupt + transient OSError reading rev.json MUST NOT truncate!
        chk_6 = tmp_path / "r32_p6_chk.jsonl"
        rev_6 = tmp_path / "r32_p6_rev.json"
        be_6 = SGLangAppWorldBackend(
            pool=pool_56, tokenizer=tok_32, llm_client=_OkLLM32(),
            full_harnesses=(h_32_0, h_32_1), p1_harnesses=(h_32_0, h_32_1),
            checkpoint_path=chk_6, reveal_ledger_path=rev_6,
        )
        be_6.begin_cohort_run("r32_p6_two_wave", (t_32_1, t_32_2), expected_num_candidates=2)
        be_6.execute_cell_batch((t_32_1, t_32_2), [(0, 0)])
        wave1_bytes = chk_6.stat().st_size
        assert wave1_bytes > 0

        orig_p_6 = be_6._persist_reveal_ledger_locked
        orig_insp_6 = be_6._inspect_authoritative_reveal_record_disk

        def _ki_after_w2_rename(*a: Any, **kw: Any) -> None:
            orig_p_6(*a, **kw)
            raise KeyboardInterrupt("ki_after_w2_rename")

        be_6._persist_reveal_ledger_locked = _ki_after_w2_rename  # type: ignore[method-assign]
        be_6._inspect_authoritative_reveal_record_disk = lambda: ("indeterminate", None, "OSError: transient_io")  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt, match="ki_after_w2_rename"):
            be_6.execute_cell_batch((t_32_1, t_32_2), [(1, 0)])
        be_6._inspect_authoritative_reveal_record_disk = orig_insp_6  # type: ignore[method-assign]
        wave2_bytes = chk_6.stat().st_size
        assert wave2_bytes > wave1_bytes, "Transient OSError reading rev.json MUST NOT truncate committed Wave-2 bytes!"
        assert len(read_committed_stage_e_checkpoints(chk_6, rev_6)) == 2
        assert len(be_6.failed_wave_physical_work()) == 0

        # Same P0-6 indeterminate protection on P1 proxy!
        chk_6p = tmp_path / "r32_p6_p1.jsonl"
        rev_6p = tmp_path / "r32_p6_p1_rev.json"
        be_6p = SGLangAppWorldBackend(
            pool=pool_56, tokenizer=tok_32, llm_client=_OkLLM32(),
            full_harnesses=(h_32_0, h_32_1), p1_harnesses=(h_32_0, h_32_1),
            checkpoint_path=chk_6p, reveal_ledger_path=rev_6p,
        )
        be_6p.begin_cohort_run("r32_p6_p1", (t_32_1,), expected_num_candidates=2)
        orig_p_6p = be_6p._persist_reveal_ledger_locked
        be_6p._persist_reveal_ledger_locked = lambda *a, **kw: (orig_p_6p(*a, **kw), (_ for _ in ()).throw(KeyboardInterrupt("ki_p1_indet")))[1]  # type: ignore[method-assign]
        be_6p._inspect_authoritative_reveal_record_disk = lambda: ("indeterminate", None, "OSError: transient_p1_io")  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt, match="ki_p1_indet"):
            be_6p.run_p1_proxy((t_32_1,))
        assert chk_6p.is_file() and chk_6p.stat().st_size > 0
        assert len(read_committed_stage_e_checkpoints(chk_6p, rev_6p)) == 2
        assert len(be_6p.failed_wave_physical_work()) == 0

    # --- 9. P1 #2: `read_committed_stage_e_checkpoints` validates FULL v2 schema BEFORE zero-byte return! ---
    bad_zero_rev = tmp_path / "r32_bad_zero_rev.json"
    bad_zero_chk = tmp_path / "r32_bad_zero_chk.jsonl"
    bad_zero_rev.write_text(
        json.dumps({
            "schema_version": "stage_e_reveal_commit_v2",
            "waves": [None],
            "committed_wave_count": 1,
            "committed_checkpoint_bytes": 0,
        }),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="p1_committed|wave"):
        read_committed_stage_e_checkpoints(bad_zero_chk, bad_zero_rev)
    bad_zero_rev.write_text(
        json.dumps({
            "schema_version": "stage_e_reveal_commit_v2",
            "p1_committed": False,
            "waves": [None],
            "committed_wave_count": 1,
            "committed_checkpoint_bytes": 0,
            "committed_checkpoint_sha256": None,
        }),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="wave\\[0\\]"):
        read_committed_stage_e_checkpoints(bad_zero_chk, bad_zero_rev)
    st_indet, rec_indet, err_indet = inspect_stage_e_reveal_commit_record_disk(bad_zero_rev)
    assert st_indet == "indeterminate" and rec_indet is None and err_indet is not None
    st_abs, rec_abs, err_abs = inspect_stage_e_reveal_commit_record_disk(tmp_path / "truly_absent.json")
    assert st_abs == "absent" and rec_abs is None and err_abs is None


def test_s2_r33_regressions_ambiguous_exposure_spawn_state_cb_admit_stage_d_e_disk(
    tmp_path: pathlib.Path,
) -> None:
    """
    S2-R33 blind-audit regression suite:
      1. P0-1: Ambiguous/duplicated hourly billing report rows AND invalid-interval rows preserve
         `possible_report_exposure_fr` ($12.47281008 -> budget_ceiling_exceeded=True, HOLD) WITHOUT
         summing duplicate copies or crediting ambiguous rows as posted compute across local
         compliance, authority reconciliation, AND finalized replay (including sub-cap duplicates!).
         Also verifies P1 #2: 600.2s monotonic ns (`01:00:00.900 -> 01:10:01.100`, whole-second UTC
         diff 601s) verifies cleanly at exact posted compute `$0.7856618` without artificial HOLD!
      2. P0-2: Interrupted `Popen` before handle return retains `spawn_state="start_outcome_unknown"`,
         `last_proc=None`, `last_group_verified_dead=False`, and `modal_pilot._finalize_subprocess_teardown`
         sets `driver_pg_verified_dead=False` / `sglang_pg_verified_dead=False` + `teardown_error`
         (never certifying unverified death!).
      3. P0-3: Unknown-startup callback (`start_outcome_unknown=True`, unset `done_ev`, `is_alive()==False`)
         published between drain and `_reserve_slot_and_key` OR between reservation and
         `_send_if_no_outstanding_callbacks` raises `PoolUnavailableError` and is NEVER pruned!
      4. P0-4: Stage D checkpoint recovery is exactly once across BOTH publication boundaries
         (interrupt right after `done_map` before `verified_ckpt_bytes`, AND simulated
         `verified_ckpt_bytes` ahead of `done_map`), verifying full-row equality and zero duplicates!
      5. P0-5: Started worker outliving bounded drain deadline (with completed Turn-1 tokens AND
         active Turn-2 call) ALWAYS attaches `unaccounted_started_workers` onto `first_exc`,
         persists explicit `"worker_still_active_at_abort"` receipt with known completed usage and
         unknown/outstanding usage BEFORE returning, and reconciles late completion ONCE without
         advancing `_ordered_reveal_ledger` (Stage E, Independent, Forked, AND Stage D)!
      6. P0-6: Stage E disk-first authority & reference agreement on BOTH error AND success exits:
         disk-ahead-of-memory catches Wave-2 mismatch (`oracle_contradiction_failed`, `mismatched==1`),
         indeterminate disk (or corrupt checkpoint prefix) reports `all_matched=None` while preserving
         BOTH files untouched (including backend recovery even when `*_commit_published` is True!),
         and absent disk on success path refuses `"measured"` without fabricating a disk commit!
    """
    import ast as _ast
    import datetime as _dt
    import hashlib as _hashlib
    import subprocess as _sp
    import threading as _threading
    import time as _time
    from decimal import Decimal

    import gateaudit.appworld_pool as _awp_33
    import gateaudit.live_sglang as _ls_33
    import scripts.h100_driver as _h100_drv
    from gateaudit.appworld_pool import PoolUnavailableError, TaskDescriptor
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig
    from gateaudit.live_sglang import (
        SGLangAppWorldBackend,
        WallClockWatchdog,
        inspect_stage_e_reveal_commit_record_disk,
        read_committed_stage_e_checkpoints,
        run_parallel_forked_cohort,
        run_parallel_independent_cohort,
    )
    from gateaudit.spend_guard import (
        apply_post_run_billing_compliance,
        compute_spend_guard_code_sha256,
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    class _MockVol33:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

    auth33 = compute_spend_guard_code_sha256()
    rates_33 = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }

    def _raw_sum_33(metered_s: str, eph_s: str, credits_s: str) -> Dict[str, Any]:
        return {
            "metered_cost": metered_s,
            "billed_cost": "0",
            "adjustments": {
                "credits": f"-{credits_s}",
                "plan_cost": "0",
                "free_storage": "0",
                "network_egress_allowance": "0",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": eph_s,
                "deployed_apps": "0",
                "volumes": "0",
                "network_egress": "0",
                "llm_tokens": "0",
            },
        }

    # --- 1. P0-1: Ambiguous / duplicated / invalid-interval hourly billing rows + P1 #2 monotonic floor ---
    t0_33 = _dt.datetime(2026, 11, 25, 1, 0, 0, tzinfo=_dt.timezone.utc)
    raw_pre_33 = _raw_sum_33("16.03", "16.03245807", "16.03")
    raw_post_33_90 = _raw_sum_33("16.93", "16.93245807", "16.93")  # +$0.90 workspace increase
    b_pre_33 = parse_and_validate_modal_billing(raw_pre_33, rates_33, platform_timeout_s=6840, now_utc=t0_33)
    b_pre_33["queried_started_utc"] = "2026-11-25T01:00:00Z"
    b_pre_33["queried_utc"] = "2026-11-25T01:00:00Z"
    b_post_33, b_err_33 = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_33_90,
        summary_started_utc="2026-11-25T02:05:00Z",
        summary_queried_utc="2026-11-25T02:05:01Z",
        rates_obj=rates_33,
    )
    assert b_err_33 is None and b_post_33 is not None

    rows_single_12 = [
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "H100", "cost": "12.00000000"},
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "CPU", "cost": "0.20000000"},
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "Memory", "cost": "0.27281008"},
    ]
    rows_dup_12 = [
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "H100", "cost": "12.00000000"},
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "H100", "cost": "12.00000000"},
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "CPU", "cost": "0.20000000"},
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "Memory", "cost": "0.27281008"},
    ]
    rows_bad_iv_12 = [
        {"object_id": "ap-r33-1", "interval_start": "not-a-timestamp", "resource": "H100", "cost": "12.00000000"},
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "CPU", "cost": "0.20000000"},
        {"object_id": "ap-r33-1", "interval_start": "2026-11-25T01:00:00", "resource": "Memory", "cost": "0.27281008"},
    ]

    for label_1, rep_rows_1, expect_posted_str in (
        ("single", rows_single_12, "12.47281008"),
        ("dup_h100", rows_dup_12, "0.47281008"),
        ("bad_iv_h100", rows_bad_iv_12, "0.47281008"),
    ):
        res_loc_1: Dict[str, Any] = {}
        obs_loc_1 = apply_post_run_billing_compliance(
            res_loc_1,
            billing_pre=b_pre_33,
            billing_post=b_post_33,
            billing_error=None,
            observed_cost="0.90",
            auth_projected_max_usd="8.9536",
            app_id="ap-r33-1",
            run_started_utc="2026-11-25T01:00:00Z",
            run_finished_utc="2026-11-25T01:10:00Z",
            resource_window_started_utc="2026-11-25T01:00:00Z",
            resource_window_finished_utc="2026-11-25T01:10:00Z",
            billing_report_rows=rep_rows_1,
            billing_report_error=None,
            container_min_cost_usd="0.7854",
            cumulative_committed_before_usd="0",
            cumulative_budget_ceiling_usd="11.50",
        )
        assert obs_loc_1 == Decimal("12.47281008"), f"{label_1}: expected $12.47281008, got {obs_loc_1}"
        assert res_loc_1["budget_ceiling_exceeded"] is True, f"{label_1}: over-cap flag MUST NOT be erased!"
        assert res_loc_1["billing_compliance_status"] == "hold_cumulative_budget_ceiling_exceeded"
        assert res_loc_1["billing_attributed_qualifying_compute_cost_exact"] == expect_posted_str

        # Verify IDENTICAL preservation across authority reconciliation AND finalized replay!
        gr_1 = tmp_path / f"sg_r33_{label_1}"
        lp_1 = gr_1 / "account_spend_ledger.json"
        vol_1 = _MockVol33()
        execute_spend_authority_op(
            vol=vol_1, guard_root=gr_1, account_ledger=lp_1, authority_sha=auth33, op="bootstrap", now_utc=t0_33,
        )
        st_1 = execute_spend_authority_op(
            vol=vol_1, guard_root=gr_1, account_ledger=lp_1, authority_sha=auth33, op="status", now_utc=t0_33,
        )
        execute_spend_authority_op(
            vol=vol_1, guard_root=gr_1, account_ledger=lp_1, authority_sha=auth33, op="reserve",
            attempt_id=f"pd_r33_{label_1}", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="13.96754193", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token=f"tok_r33_{label_1}_1234567890",
            expected_authority_code_sha256=auth33,
            billing_pre_queried_utc="2026-11-25T01:00:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st_1["ledger_state_sha256"],
            billing_pre_raw_summary=raw_pre_33, billing_pre_rates=rates_33, now_utc=t0_33,
        )
        execute_spend_authority_op(
            vol=vol_1, guard_root=gr_1, account_ledger=lp_1, authority_sha=auth33, op="claim",
            attempt_id=f"pd_r33_{label_1}", ticket_token=f"tok_r33_{label_1}_1234567890",
            mode="path_d_pilot", max_allocation_minutes=114, expected_authority_code_sha256=auth33,
            modal_app_id="ap-r33-1", now_utc=t0_33,
        )
        write_volume_terminal_marker(gr_1, f"pd_r33_{label_1}", {
            "version": "gateaudit_terminal_marker_v2",
            "attempt_id": f"pd_r33_{label_1}", "mode": "path_d_pilot", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T01:00:00Z", "terminal_utc": "2026-11-25T01:10:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 600_000_000_000, "pre_commit_container_s": 600.0,
            "fatal_error": None, "modal_app_id": "ap-r33-1",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        ev_1 = {
            "attempt_id": f"pd_r33_{label_1}", "app_id": "ap-r33-1",
            "billing_pre": b_pre_33, "billing_post": b_post_33, "billing_error": None,
            "billing_report_rows": rep_rows_1, "billing_report_error": None,
            "run_started_utc": "2026-11-25T01:00:00Z", "run_finished_utc": "2026-11-25T01:10:00Z",
            "resource_window_started_utc": "2026-11-25T01:00:00Z", "resource_window_finished_utc": "2026-11-25T01:10:00Z",
            "container_min_cost_usd": "0.7854", "post_commit_container_ns": 600_000_000_000,
        }
        rec_1 = execute_spend_authority_op(
            vol=vol_1, guard_root=gr_1, account_ledger=lp_1, authority_sha=auth33, op="reconcile",
            attempt_id=f"pd_r33_{label_1}", requested_status="completed_ok", observed_cost_usd="12.47281008",
            expected_authority_code_sha256=auth33,
            billing_status="hold_cumulative_budget_ceiling_exceeded",
            billing_evidence=ev_1,
            now_utc=_dt.datetime(2026, 11, 25, 2, 6, 0, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec_1["billing_status"] == "hold_cumulative_budget_ceiling_exceeded"
        assert rec_1["reconciled_cost_usd_exact"] == "12.47281008"
        assert rec_1["billing_posted_attributed_cost_exact"] == expect_posted_str
        if label_1 != "single":
            assert Decimal(rec_1["billing_unresolved_allocation_exposure_exact"]) >= Decimal("12")
        # Replay the same ambiguous report onto the finalized row -> distinction preserved!
        rec_1_rep = execute_spend_authority_op(
            vol=vol_1, guard_root=gr_1, account_ledger=lp_1, authority_sha=auth33, op="reconcile",
            attempt_id=f"pd_r33_{label_1}", requested_status="completed_ok", observed_cost_usd="12.47281008",
            expected_authority_code_sha256=auth33,
            billing_status="hold_cumulative_budget_ceiling_exceeded",
            billing_evidence=ev_1,
            now_utc=_dt.datetime(2026, 11, 25, 2, 7, 0, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec_1_rep["billing_status"] == "hold_cumulative_budget_ceiling_exceeded"
        assert rec_1_rep["reconciled_cost_usd_exact"] == "12.47281008"
        assert rec_1_rep["billing_posted_attributed_cost_exact"] == expect_posted_str
        if label_1 != "single":
            assert Decimal(rec_1_rep["billing_unresolved_allocation_exposure_exact"]) >= Decimal("12")

    # (1e) P1 #2: 600.2s monotonic ns (`01:00:00.900 -> 01:10:01.100`, whole-second UTC diff 601s)
    # MUST verify cleanly at exact posted compute `$0.7856618` (no artificial `$0.786709` HOLD!)
    gr_p12 = tmp_path / "sg_r33_p12_mono"
    lp_p12 = gr_p12 / "account_spend_ledger.json"
    vol_p12 = _MockVol33()
    execute_spend_authority_op(
        vol=vol_p12, guard_root=gr_p12, account_ledger=lp_p12, authority_sha=auth33, op="bootstrap", now_utc=t0_33,
    )
    st_p12 = execute_spend_authority_op(
        vol=vol_p12, guard_root=gr_p12, account_ledger=lp_p12, authority_sha=auth33, op="status", now_utc=t0_33,
    )
    raw_pre_p12 = _raw_sum_33("16.03", "16.03245807", "16.03")
    raw_post_p12 = _raw_sum_33("16.82", "16.81811987", "16.82")  # exact +0.7856618, cent-rounded +0.79
    execute_spend_authority_op(
        vol=vol_p12, guard_root=gr_p12, account_ledger=lp_p12, authority_sha=auth33, op="reserve",
        attempt_id="pf_r33_600_2", mode="preflight", max_allocation_minutes=10,
        remaining_free_credit_usd="13.96754193", caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124", ticket_token="tok_r33_600_2_1234567890",
        expected_authority_code_sha256=auth33,
        billing_pre_queried_utc="2026-11-25T01:00:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=st_p12["ledger_state_sha256"],
        billing_pre_raw_summary=raw_pre_p12, billing_pre_rates=rates_33, now_utc=t0_33,
    )
    execute_spend_authority_op(
        vol=vol_p12, guard_root=gr_p12, account_ledger=lp_p12, authority_sha=auth33, op="claim",
        attempt_id="pf_r33_600_2", ticket_token="tok_r33_600_2_1234567890",
        mode="preflight", max_allocation_minutes=10, expected_authority_code_sha256=auth33,
        modal_app_id="ap-r33-6002", now_utc=t0_33,
    )
    write_volume_terminal_marker(gr_p12, "pf_r33_600_2", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "pf_r33_600_2", "mode": "preflight", "owner_claimed": True,
        "alloc_start_utc": "2026-11-25T01:00:00Z", "terminal_utc": "2026-11-25T01:10:01Z",
        "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
        "pre_commit_container_ns": 600_200_000_000, "pre_commit_container_s": 600.2,
        "fatal_error": None, "modal_app_id": "ap-r33-6002",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    b_pre_p12 = parse_and_validate_modal_billing(raw_pre_p12, rates_33, platform_timeout_s=600, now_utc=t0_33)
    b_pre_p12["queried_started_utc"] = "2026-11-25T01:00:00Z"
    b_pre_p12["queried_utc"] = "2026-11-25T01:00:00Z"
    b_post_p12, b_err_p12 = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_p12,
        summary_started_utc="2026-11-25T02:05:00Z", summary_queried_utc="2026-11-25T02:05:01Z",
        rates_obj=rates_33,
    )
    assert b_err_p12 is None and b_post_p12 is not None
    rec_p12 = execute_spend_authority_op(
        vol=vol_p12, guard_root=gr_p12, account_ledger=lp_p12, authority_sha=auth33, op="reconcile",
        attempt_id="pf_r33_600_2", requested_status="completed_ok", observed_cost_usd="0.79",
        expected_authority_code_sha256=auth33,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence={
            "attempt_id": "pf_r33_600_2", "app_id": "ap-r33-6002",
            "billing_pre": b_pre_p12, "billing_post": b_post_p12, "billing_error": None,
            "billing_report_rows": [
                {"object_id": "ap-r33-6002", "interval_start": "2026-11-25T01:00:00", "resource": "H100", "cost": "0.65855278"},
                {"object_id": "ap-r33-6002", "interval_start": "2026-11-25T01:00:00", "resource": "CPU", "cost": "0.06308769"},
                {"object_id": "ap-r33-6002", "interval_start": "2026-11-25T01:00:00", "resource": "Memory", "cost": "0.06402133"},
            ],
            "billing_report_error": None,
            "run_started_utc": "2026-11-25T01:00:00Z", "run_finished_utc": "2026-11-25T01:10:01Z",
            "resource_window_started_utc": "2026-11-25T01:00:00Z", "resource_window_finished_utc": "2026-11-25T01:10:01Z",
            "container_min_cost_usd": "0.7856618", "post_commit_container_ns": 600_200_000_000,
        },
        now_utc=_dt.datetime(2026, 11, 25, 2, 6, 0, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_p12["billing_status"] == "verified_zero_billed_attributed_credit_only"
    assert rec_p12["billing_authority_verified"] is True

    # --- 2. P0-2: Interrupted Popen without returned handle retains `start_outcome_unknown` & `unverified_stop` ---
    wd_33 = WallClockWatchdog(max_wall_seconds=30.0, grace_seconds=2.0)
    assert wd_33.spawn_state == "not_attempted"
    orig_popen_33 = _ls_33.subprocess.Popen
    child_created_flag = [False]

    def _ki_before_popen_return(*_a: Any, **_kw: Any) -> Any:
        child_created_flag[0] = True
        raise KeyboardInterrupt("ki_after_fork_before_popen_return")

    try:
        _ls_33.subprocess.Popen = _ki_before_popen_return  # type: ignore[misc]
        with pytest.raises(KeyboardInterrupt, match="ki_after_fork_before_popen_return"):
            wd_33.run_command(["/bin/true"])
    finally:
        _ls_33.subprocess.Popen = orig_popen_33  # type: ignore[misc]
    assert child_created_flag[0] is True
    assert wd_33.spawn_state == "start_outcome_unknown"
    assert wd_33.last_proc is None
    assert wd_33.last_group_verified_dead is False

    # Load exact verbatim `_finalize_subprocess_teardown` from `scripts/modal_pilot.py` via AST
    # (avoids importing Modal SDK inside local `.venv` pytest) and test all 3 spawn states!
    mp_src = (pathlib.Path(__file__).resolve().parent.parent / "scripts" / "modal_pilot.py").read_text(encoding="utf-8")
    mp_ast = _ast.parse(mp_src)
    fn_nodes = [n for n in mp_ast.body if isinstance(n, _ast.FunctionDef) and n.name == "_finalize_subprocess_teardown"]
    assert len(fn_nodes) == 1
    mp_ns: Dict[str, Any] = {"subprocess": _sp, "Any": Any}
    exec(compile(_ast.Module(body=fn_nodes, type_ignores=[]), "modal_pilot_teardown", "exec"), mp_ns)
    _fin_sub_33 = mp_ns["_finalize_subprocess_teardown"]

    d_dead, s_dead, t_err = _fin_sub_33(
        ticket_claimed=True,
        driver_spawn_state="start_outcome_unknown",
        driver_watchdog=wd_33,
        driver_pg_verified_dead=False,
        sgl_spawn_state="not_attempted",
        sgl_proc=None,
        sgl_pgid=None,
        sglang_pg_verified_dead=False,
        teardown_error=None,
        kill_pg_fn=lambda *_a, **_kw: True,
    )
    assert d_dead is False, "Attempted driver Popen without returned handle MUST NEVER certify dead!"
    assert s_dead is True, "Unattempted SGLang spawn with claimed ticket may certify dead"
    assert t_err is not None and "driver_pg" in t_err

    d_dead2, s_dead2, t_err2 = _fin_sub_33(
        ticket_claimed=True,
        driver_spawn_state="not_attempted",
        driver_watchdog=None,
        driver_pg_verified_dead=False,
        sgl_spawn_state="start_outcome_unknown",
        sgl_proc=None,
        sgl_pgid=None,
        sglang_pg_verified_dead=False,
        teardown_error=None,
        kill_pg_fn=lambda *_a, **_kw: True,
    )
    assert d_dead2 is True
    assert s_dead2 is False, "Attempted SGLang Popen without returned handle MUST NEVER certify dead!"
    assert t_err2 is not None and "sglang_pg" in t_err2

    # --- 3. P0-3: Unknown-startup callback entry MUST NOT be pruned or bypassed at admission OR enqueue! ---
    class _DeadLookingThread:
        def is_alive(self) -> bool:
            return False

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    unk_ev = _threading.Event()
    unk_entry = (_DeadLookingThread(), "exp_r33", "t_r33", _time.monotonic(), unk_ev, True)
    assert _awp_33._cb_entry_is_pending(unk_entry) is True

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=0.05) as pool_cb:
        # (3A) Published between initial drain and `_reserve_slot_and_key` lock check: MUST raise & retain!
        orig_drain_33 = pool_cb._ensure_no_outstanding_callbacks

        def _publish_after_drain() -> None:
            orig_drain_33()
            with _awp_33._PROCESS_CB_LOCK:
                _awp_33._PROCESS_OUTSTANDING_CALLBACKS.append(unk_entry)

        pool_cb._ensure_no_outstanding_callbacks = _publish_after_drain  # type: ignore[method-assign]
        try:
            with pytest.raises(PoolUnavailableError, match="callback thread"):
                pool_cb._reserve_slot_and_key(0, ("exp_33_a", "req_33_a"))
            with _awp_33._PROCESS_CB_LOCK:
                assert unk_entry in _awp_33._PROCESS_OUTSTANDING_CALLBACKS, (
                    "_reserve_slot_and_key MUST NOT prune unknown-startup callback!"
                )
        finally:
            pool_cb._ensure_no_outstanding_callbacks = orig_drain_33  # type: ignore[method-assign]
            with _awp_33._PROCESS_CB_LOCK:
                while unk_entry in _awp_33._PROCESS_OUTSTANDING_CALLBACKS:
                    _awp_33._PROCESS_OUTSTANDING_CALLBACKS.remove(unk_entry)

        # (3B) Published between `_reserve_slot_and_key` and `_send_if_no_outstanding_callbacks`: MUST raise & retain!
        slot_cb = pool_cb._slots[0]
        with _awp_33._PROCESS_CB_LOCK:
            _awp_33._PROCESS_OUTSTANDING_CALLBACKS.append(unk_entry)
        try:
            with pytest.raises(PoolUnavailableError, match="callback thread"):
                pool_cb._send_if_no_outstanding_callbacks(slot_cb, {"op": "noop"})
            with _awp_33._PROCESS_CB_LOCK:
                assert unk_entry in _awp_33._PROCESS_OUTSTANDING_CALLBACKS, (
                    "_send_if_no_outstanding_callbacks MUST NOT prune unknown-startup callback!"
                )
        finally:
            with _awp_33._PROCESS_CB_LOCK:
                while unk_entry in _awp_33._PROCESS_OUTSTANDING_CALLBACKS:
                    _awp_33._PROCESS_OUTSTANDING_CALLBACKS.remove(unk_entry)

    # --- 4. P0-4: Stage D exactly-once checkpoint recovery at BOTH publication boundaries ---
    # (4A) Interrupt right AFTER `done_map[(tid, c)] = rec_out` and BEFORE `verified_ckpt_bytes[0]` update!
    orig_stat_33 = pathlib.Path.stat
    d_out_33a = tmp_path / "r33_stage_d_after_done_map"
    stat_fired_33a = [False]

    def _ki_on_post_append_stat(self_p: pathlib.Path, *a: Any, **kw: Any) -> Any:
        # Trigger once right after `_append_jsonl` writes the first Stage D P1 row (inside `_commit_completed_job_once`)
        res_st = orig_stat_33(self_p, *a, **kw)
        if (
            not stat_fired_33a[0]
            and self_p.name == "stage_d_p1_cells.jsonl"
            and self_p.parent == d_out_33a
            and res_st.st_size > 0
        ):
            stat_fired_33a[0] = True
            raise KeyboardInterrupt("ki_between_done_map_and_verified_bytes")
        return res_st

    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv_33a:
        try:
            pathlib.Path.stat = _ki_on_post_append_stat  # type: ignore[method-assign]
            with pytest.raises(KeyboardInterrupt, match="ki_between_done_map_and_verified_bytes"):
                _run_path_d_pilot(
                    model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_33a.base_url,
                    out_dir=d_out_33a, num_workers=2, step_timeout_s=5.0, task_timeout_s=15.0,
                    regime="A_same_oracle_deterministic", image_tag="test-local",
                    deadline_epoch=None, anchor_phase1b_dir=None, amendment_id="S2-R1-PATH-D",
                    pool_backend="local_sqlite", use_mock_tokenizer=True,
                )
        finally:
            pathlib.Path.stat = orig_stat_33  # type: ignore[method-assign]
    assert stat_fired_33a[0] is True
    p1_ckpt_33a = d_out_33a / "stage_d_p1_cells.jsonl"
    assert p1_ckpt_33a.is_file()
    rows_33a = [json.loads(ln) for ln in p1_ckpt_33a.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keys_33a = [(r["task_id"], r["candidate"]) for r in rows_33a]
    assert len(keys_33a) == len(set(keys_33a)) >= 1, f"Duplicate or lost Stage D row at Boundary C: {keys_33a}"

    # (4B) Interrupt AFTER `_append_jsonl` where on-disk prefix already has the row (verifying
    # `_sync_done_map_from_verified_prefix_locked` rebuilds `done_map` from disk and produces exact full-row match!)
    d_out_33b = tmp_path / "r33_stage_d_prefix_rebuild"
    orig_append_33b = _h100_drv._append_jsonl
    first_appended_rec_33b: List[Dict[str, Any]] = []

    def _capture_and_ki_33b(path: pathlib.Path, obj: Mapping[str, Any]) -> None:
        orig_append_33b(path, obj)
        if path.name == "stage_d_p1_cells.jsonl" and not first_appended_rec_33b:
            first_appended_rec_33b.append(dict(obj))
            raise KeyboardInterrupt("ki_after_first_p1_append_full_row_check")

    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv_33b:
        try:
            _h100_drv._append_jsonl = _capture_and_ki_33b  # type: ignore[assignment]
            with pytest.raises(KeyboardInterrupt, match="ki_after_first_p1_append_full_row_check"):
                _run_path_d_pilot(
                    model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_33b.base_url,
                    out_dir=d_out_33b, num_workers=2, step_timeout_s=5.0, task_timeout_s=15.0,
                    regime="A_same_oracle_deterministic", image_tag="test-local",
                    deadline_epoch=None, anchor_phase1b_dir=None, amendment_id="S2-R1-PATH-D",
                    pool_backend="local_sqlite", use_mock_tokenizer=True,
                )
        finally:
            _h100_drv._append_jsonl = orig_append_33b  # type: ignore[assignment]
    assert len(first_appended_rec_33b) == 1
    rows_33b = [
        json.loads(ln)
        for ln in (d_out_33b / "stage_d_p1_cells.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    matched_33b = [
        r for r in rows_33b
        if (r["task_id"], r["candidate"])
        == (first_appended_rec_33b[0]["task_id"], first_appended_rec_33b[0]["candidate"])
    ]
    assert len(matched_33b) == 1, f"Expected exactly ONE row on disk, got {len(matched_33b)}"
    assert matched_33b[0] == first_appended_rec_33b[0], "Full-row equality mismatch (no batch_incomplete duplicate!)"

    # --- 5. P0-5: Active worker outlives bounded drain deadline (Stage E, Independent, Forked, Stage D) ---
    tok_33 = MockTestTokenizer()
    t_33_1 = TaskDescriptor("fam33_1", "fam33", "dev", 1, "do task 1")
    t_33_2 = TaskDescriptor("fam33_2", "fam33", "dev", 2, "do task 2")
    h_33_0 = HarnessConfig(
        name="S0", strategy="full_history", max_steps=4, max_context_tokens=512,
        max_generation_tokens=64, temperature=0.0, top_p=1.0, decode_seed=42, system_prompt="sys0",
    )
    h_33_1 = HarnessConfig(
        name="S1", strategy="full_history", max_steps=4, max_context_tokens=512,
        max_generation_tokens=64, temperature=0.0, top_p=1.0, decode_seed=42, system_prompt="sys1",
    )

    def _make_pausing_sglang_client(pause_ev: _threading.Event, release_ev: _threading.Event) -> _ls_33.SGLangHTTPClient:
        cli = _ls_33.SGLangHTTPClient("http://127.0.0.1:9", tokenizer=tok_33, request_timeout_s=5.0)
        call_n = [0]

        def _fake_gen(
            token_ids: Tuple[int, ...],
            rendered_text: str,
            max_generation_tokens: int,
            temperature: float,
            top_p: float,
            decode_seed: int,
            **_kw: Any,
        ) -> LLMResponse:
            call_n[0] += 1
            if call_n[0] == 1:
                # Turn 1 completes with real python action (100 prompt, 19 completion) so worker enters Turn 2!
                out_t1 = "```python\nx = 1\n```"
                out_ids1 = tuple(out_t1.encode("utf-8"))
                return LLMResponse(
                    assistant_text=out_t1,
                    action_code="x = 1",
                    prompt_tokens=100,
                    completion_tokens=len(out_ids1),
                    kv_cached_tokens=0,
                    simulated_or_wall_ms=1.0,
                    completion_token_ids=out_ids1,
                )
            # Turn 2 blocks past drain deadline!
            pause_ev.set()
            release_ev.wait(timeout=5.0)
            out_t2 = "TASK_COMPLETE"
            out_ids2 = tuple(out_t2.encode("utf-8"))
            return LLMResponse(
                assistant_text=out_t2,
                action_code=None,
                prompt_tokens=150,
                completion_tokens=len(out_ids2),
                kv_cached_tokens=50,
                simulated_or_wall_ms=1.0,
                completion_token_ids=out_ids2,
            )

        cli.generate_from_token_ids = _fake_gen  # type: ignore[method-assign]
        return cli

    # (5A) Stage E: worker paused on Turn 2 + executor start exception + drain clock expired!
    pause_5e = _threading.Event()
    release_5e = _threading.Event()
    cli_5e = _make_pausing_sglang_client(pause_5e, release_5e)
    orig_tpe_33 = _ls_33.ThreadPoolExecutor
    orig_mono_33 = _ls_33.time.monotonic
    clock_armed_5e = [False]
    clock_ticks_5e = [0]

    def _advancing_mono_5e() -> float:
        base = orig_mono_33()
        if clock_armed_5e[0]:
            clock_ticks_5e[0] += 1
            return base + clock_ticks_5e[0] * 100.0
        return base

    class _StartFailSecondExec(orig_tpe_33):  # type: ignore[misc,valid-type]
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self._n_sub = 0

        def submit(self, fn: Any, /, *a: Any, **kw: Any) -> Any:
            self._n_sub += 1
            if self._n_sub == 1:
                t_bg = _threading.Thread(target=fn, args=a, kwargs=kw, daemon=True)
                t_bg.start()
                assert pause_5e.wait(timeout=5.0)
                clock_armed_5e[0] = True
                raise RuntimeError("executor_start_fail_second_coord")
            raise RuntimeError("unexpected_second_submit")

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_5e:
        be_5e = SGLangAppWorldBackend(
            pool=pool_5e, tokenizer=tok_33, llm_client=cli_5e,
            full_harnesses=(h_33_0, h_33_1), p1_harnesses=(h_33_0, h_33_1),
            step_timeout_s=100_000.0, task_timeout_s=200_000.0,
            checkpoint_path=tmp_path / "r33_5e.jsonl",
            reveal_ledger_path=tmp_path / "r33_5e_rev.json",
            failed_wave_work_path=tmp_path / "r33_5e_fw.jsonl",
        )
        be_5e.begin_cohort_run("r33_5e", (t_33_1,), expected_num_candidates=2)
        try:
            _ls_33.ThreadPoolExecutor = _StartFailSecondExec  # type: ignore[misc]
            _ls_33.time.monotonic = _advancing_mono_5e  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="executor_start_fail_second_coord") as exc_5e:
                be_5e.execute_cell_batch((t_33_1,), [(0, 0), (0, 1)])
        finally:
            _ls_33.ThreadPoolExecutor = orig_tpe_33  # type: ignore[misc]
            _ls_33.time.monotonic = orig_mono_33  # type: ignore[assignment]

        # BEFORE releasing worker: unaccounted coordinate + active-at-abort receipt with known Turn-1 usage!
        assert getattr(exc_5e.value, "unaccounted_started_workers", None) == ((0, 0),)
        assert be_5e.ordered_reveal_ledger() == ()
        fw_before = be_5e.failed_wave_physical_work()
        assert len(fw_before) == 1
        assert fw_before[0]["status"] == "worker_still_active_at_abort"
        assert fw_before[0]["worker_still_active"] is True
        assert fw_before[0]["has_unknown_llm_usage"] is True
        assert fw_before[0]["llm_calls_completed"] == 1
        assert fw_before[0]["completed_prompt_tokens"] == 100
        assert fw_before[0]["completed_completion_tokens"] == 19
        assert fw_before[0]["llm_calls_outstanding"] >= 1
        assert fw_before[0]["logical_reveal_committed"] is False

        # Release worker: late completion reconciles ONCE without advancing reveal ledger!
        release_5e.set()
        for _ in range(50):
            fw_after = be_5e.failed_wave_physical_work()
            if any(r.get("late_completion_reconciled") is True for r in fw_after):
                break
            _time.sleep(0.02)
        fw_after = be_5e.failed_wave_physical_work()
        late_recs = [r for r in fw_after if r.get("late_completion_reconciled") is True]
        assert len(late_recs) == 1, f"Expected exactly 1 late reconciled receipt, got {fw_after}"
        assert late_recs[0]["worker_still_active"] is False
        assert late_recs[0]["logical_reveal_committed"] is False
        assert be_5e.ordered_reveal_ledger() == (), "Late worker completion MUST NOT advance reveal ledger!"

    # (5B) Independent & Forked cohorts: active-at-abort receipt + `unaccounted_started_workers` + late reconcile!
    for route_5b in ("indep", "fork"):
        p_ev = _threading.Event()
        r_ev = _threading.Event()
        cli_5b = _make_pausing_sglang_client(p_ev, r_ev)
        armed_5b = [False]
        ticks_5b = [0]

        def _advancing_mono_5b(
            _armed: List[bool] = armed_5b, _ticks: List[int] = ticks_5b
        ) -> float:
            base = orig_mono_33()
            if _armed[0]:
                _ticks[0] += 1
                return base + _ticks[0] * 100.0
            return base

        class _StartFailExec5B(orig_tpe_33):  # type: ignore[misc,valid-type]
            def __init__(self, *a: Any, **kw: Any) -> None:
                super().__init__(*a, **kw)
                self._n_sub = 0

            def submit(self, fn: Any, /, *a: Any, **kw: Any) -> Any:
                self._n_sub += 1
                if self._n_sub == 1:
                    t_bg = _threading.Thread(target=fn, args=a, kwargs=kw, daemon=True)
                    t_bg.start()
                    assert p_ev.wait(timeout=5.0)
                    armed_5b[0] = True
                    raise RuntimeError(f"start_fail_{route_5b}")
                raise RuntimeError(f"start_fail_{route_5b}_sub2")

        h_fork_1 = HarnessConfig(
            name="S1_same_root", strategy="full_history", max_steps=4, max_context_tokens=512,
            max_generation_tokens=64, temperature=0.0, top_p=1.0, decode_seed=42, system_prompt="sys0",
        )
        with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_5b:
            try:
                _ls_33.ThreadPoolExecutor = _StartFailExec5B  # type: ignore[misc]
                _ls_33.time.monotonic = _advancing_mono_5b  # type: ignore[assignment]
                with pytest.raises(RuntimeError, match=f"start_fail_{route_5b}") as exc_5b:
                    if route_5b == "indep":
                        run_parallel_independent_cohort(
                            pool=pool_5b, tasks=(t_33_1,), harnesses=(h_33_0, h_33_1),
                            tokenizer=tok_33, llm=cli_5b, step_timeout_s=100_000.0, task_timeout_s=200_000.0,
                        )
                    else:
                        run_parallel_forked_cohort(
                            pool=pool_5b, tasks=(t_33_1,), harnesses=(h_33_0, h_fork_1),
                            tokenizer=tok_33, llm=cli_5b, step_timeout_s=100_000.0, task_timeout_s=200_000.0,
                        )
            finally:
                _ls_33.ThreadPoolExecutor = orig_tpe_33  # type: ignore[misc]
                _ls_33.time.monotonic = orig_mono_33  # type: ignore[assignment]
            assert len(getattr(exc_5b.value, "unaccounted_started_workers", ())) == 1
            tel_attr = "failed_cell_telemetry" if route_5b == "indep" else "failed_branch_telemetry"
            ftel = getattr(exc_5b.value, tel_attr, ())
            assert any(
                r.get("status") == "worker_still_active_at_abort"
                and r.get("has_unknown_llm_usage") is True
                and r.get("completed_prompt_tokens_total") == 100
                for r in ftel
            ), f"{route_5b}: missing active-at-abort telemetry with completed Turn-1 usage: {ftel}"
            r_ev.set()
            late_list = getattr(exc_5b.value, "late_reconciled_telemetry", [])
            for _ in range(50):
                if len(late_list) >= 1:
                    break
                _time.sleep(0.02)
            assert len(late_list) == 1 and late_list[0].get("late_completion_reconciled") is True

    # --- 6. P0-6: Stage E disk-first authority & reference agreement on BOTH exits + indeterminate preservation ---
    # (6A) Disk-ahead-of-memory: Wave 1 matches ref, Wave 2 committed on disk mismatches ref, memory only has Wave 1!
    e_out_6a = tmp_path / "r33_stage_e_disk_ahead"
    e_out_6a.mkdir()
    ref_6a = {(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 1}
    chk_6a = e_out_6a / "stage_e_live_audit_cells.jsonl"
    rev_6a = e_out_6a / "stage_e_ordered_reveal_ledger.json"

    class _DummyFlushClient6:
        def verify_flush_with_sentinel(self, _tok: Any) -> Dict[str, Any]:
            return {"ok": True}

    orig_run_scp_33 = _h100_drv.run_sealed_cohort_policy

    def _sim_disk_ahead_mismatch(**kw: Any) -> Any:
        be_in = kw["backend"]
        # Memory only sees Wave 1 matching reference!
        be_in._ordered_reveal_ledger = [((0, 0, 1),)]
        # Disk already committed Wave 1 (matching) + Wave 2 (MISMATCH: (1, 0, 0) != ref 1)!
        chk_bytes = (
            json.dumps({"task_index": 0, "candidate": 0, "tgc_pass": 1}) + "\n"
            + json.dumps({"task_index": 1, "candidate": 0, "tgc_pass": 0}) + "\n"
        ).encode("utf-8")
        chk_6a.write_bytes(chk_bytes)
        rev_6a.write_text(
            json.dumps({
                "schema_version": "stage_e_reveal_commit_v2",
                "waves": [[[0, 0, 1]], [[1, 0, 0]]],
                "committed_wave_count": 2,
                "p1_committed": False,
                "committed_checkpoint_bytes": len(chk_bytes),
                "committed_checkpoint_sha256": _hashlib.sha256(chk_bytes).hexdigest(),
            }),
            encoding="utf-8",
        )
        raise RuntimeError("interrupted_after_wave2_disk_commit")

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=1.0) as pool_6:
        try:
            _h100_drv.run_sealed_cohort_policy = _sim_disk_ahead_mismatch  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="Stage E fixed-oracle contradiction"):
                _h100_drv.run_stage_e_live_smoke(
                    smoke_tasks=(t_33_1, t_33_2),
                    ref_outcomes=ref_6a,
                    cal_source="none_fixed_lazy_row_no_target_model",
                    smoke_policy_arm="fixed_lazy_row",
                    sel=None,
                    pool=pool_6,
                    tok=tok_33,
                    client=_DummyFlushClient6(),  # type: ignore[arg-type]
                    regime="A_same_oracle_deterministic",
                    s_full_h=(h_33_0, h_33_1),
                    s_p1_h=(h_33_0, h_33_1),
                    step_timeout_s=5.0,
                    task_timeout_s=15.0,
                    out_dir=e_out_6a,
                    config_sha="a" * 64,
                    expected_digest_kind="local_sqlite_v1",
                )
        finally:
            _h100_drv.run_sealed_cohort_policy = orig_run_scp_33  # type: ignore[assignment]

        smoke_6a = json.loads((e_out_6a / "stage_e_live_audit_smoke.json").read_text(encoding="utf-8"))
        assert smoke_6a["status"] == "oracle_contradiction_failed"
        assert smoke_6a["ordered_reveal_waves_count"] == 2
        assert smoke_6a["same_oracle_revealed_cell_validation_passed"] is False
        agree_6a = smoke_6a["revealed_cell_reference_agreement"]
        assert agree_6a["revealed_cells_checked"] == 2
        assert agree_6a["revealed_cells_matched"] == 1
        assert agree_6a["mismatched_cells"] == 1
        assert agree_6a["all_matched"] is False

        # (6B) Indeterminate disk commit on error exit: validation is unknown (`all_matched=None`) & BOTH files untouched!
        e_out_6b = tmp_path / "r33_stage_e_indet_err"
        e_out_6b.mkdir()
        chk_6b = e_out_6b / "stage_e_live_audit_cells.jsonl"
        rev_6b = e_out_6b / "stage_e_ordered_reveal_ledger.json"
        chk_6b_orig = b'{"task_index": 0, "candidate": 0, "tgc_pass": 1}\n'
        rev_6b_orig = b"{corrupt_json_commit"
        chk_6b.write_bytes(chk_6b_orig)
        rev_6b.write_bytes(rev_6b_orig)

        def _sim_indet_err(**kw: Any) -> Any:
            kw["backend"]._ordered_reveal_ledger = [((0, 0, 1),)]
            raise RuntimeError("interrupted_with_corrupt_commit")

        try:
            _h100_drv.run_sealed_cohort_policy = _sim_indet_err  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="interrupted_with_corrupt_commit"):
                _h100_drv.run_stage_e_live_smoke(
                    smoke_tasks=(t_33_1, t_33_2),
                    ref_outcomes=ref_6a,
                    cal_source="none_fixed_lazy_row_no_target_model",
                    smoke_policy_arm="fixed_lazy_row",
                    sel=None,
                    pool=pool_6,
                    tok=tok_33,
                    client=_DummyFlushClient6(),  # type: ignore[arg-type]
                    regime="A_same_oracle_deterministic",
                    s_full_h=(h_33_0, h_33_1),
                    s_p1_h=(h_33_0, h_33_1),
                    step_timeout_s=5.0,
                    task_timeout_s=15.0,
                    out_dir=e_out_6b,
                    config_sha="a" * 64,
                    expected_digest_kind="local_sqlite_v1",
                )
        finally:
            _h100_drv.run_sealed_cohort_policy = orig_run_scp_33  # type: ignore[assignment]
        assert rev_6b.read_bytes() == rev_6b_orig, "Indeterminate commit file MUST remain untouched!"
        assert chk_6b.read_bytes() == chk_6b_orig, "Checkpoint file MUST remain untouched on indeterminate commit!"
        smoke_6b = json.loads((e_out_6b / "stage_e_live_audit_smoke.json").read_text(encoding="utf-8"))
        assert smoke_6b["status"] == "execution_failed"
        assert smoke_6b["same_oracle_revealed_cell_validation_passed"] is None
        assert smoke_6b["ordered_reveal_waves_count"] is None
        assert smoke_6b["revealed_cell_reference_agreement"]["available"] is False
        assert smoke_6b["revealed_cell_reference_agreement"]["all_matched"] is None

        # (6C) Success exit with ABSENT disk commit: MUST raise RuntimeError, NEVER return `measured` or write commit!
        e_out_6c = tmp_path / "r33_stage_e_absent_ok"
        e_out_6c.mkdir()

        class _FakeCohortRec6C:
            cohort_id = "dev_path_d_smoke_blk1"
            policy_arm = "fixed_lazy_row"
            stage0_action = "fixed_lazy_row"
            final_action = "fixed_lazy_row"
            winner = 0
            oracle_correct_vs_cohort_winner = True
            winner_cohort_tgc = 1.0
            p1_matrix_sha256 = None
            paid_cells = 1
            paid_tasks = 1
            paid_waves = 1
            early_certificate = False
            stage0_wall_ms = 1.0
            stage1_wall_ms = 1.0
            p1_reported_ms = 0.0
            execution_reported_ms = 10.0
            controller_wall_ms = 12.0
            route_commit_sha256 = "b" * 64

        def _sim_absent_disk_ok(**kw: Any) -> Any:
            kw["backend"]._ordered_reveal_ledger = [((0, 0, 1),)]
            return _FakeCohortRec6C()

        try:
            _h100_drv.run_sealed_cohort_policy = _sim_absent_disk_ok  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="absent after audit"):
                _h100_drv.run_stage_e_live_smoke(
                    smoke_tasks=(t_33_1, t_33_2),
                    ref_outcomes=ref_6a,
                    cal_source="none_fixed_lazy_row_no_target_model",
                    smoke_policy_arm="fixed_lazy_row",
                    sel=None,
                    pool=pool_6,
                    tok=tok_33,
                    client=_DummyFlushClient6(),  # type: ignore[arg-type]
                    regime="A_same_oracle_deterministic",
                    s_full_h=(h_33_0, h_33_1),
                    s_p1_h=(h_33_0, h_33_1),
                    step_timeout_s=5.0,
                    task_timeout_s=15.0,
                    out_dir=e_out_6c,
                    config_sha="a" * 64,
                    expected_digest_kind="local_sqlite_v1",
                )
        finally:
            _h100_drv.run_sealed_cohort_policy = orig_run_scp_33  # type: ignore[assignment]
        assert not (e_out_6c / "stage_e_ordered_reveal_ledger.json").exists(), (
            "Absent disk commit MUST NOT be fabricated from memory on success exit!"
        )
        smoke_6c = json.loads((e_out_6c / "stage_e_live_audit_smoke.json").read_text(encoding="utf-8"))
        assert smoke_6c["status"] == "execution_failed"
        assert smoke_6c["reveal_commit_disk_state"] == "absent"


def test_s2_r34_regressions_order_indep_teardown_drain_counts_cb_stage_d_e(
    tmp_path: pathlib.Path,
) -> None:
    """
    S2-R34 blind-audit regression suite:
      1. P0-1: Field-order-independent duplicate `object_id` adverse recovery AND identical
         malformed/missing-resource row deduplication (two identical `$6` invalid-interval rows
         retain `$6`, NOT `$12`, while duplicate `object_id` in EITHER order retains `$12` over-cap
         exposure across local compliance, authority settlement, and finalized replay, with ZERO
         posted compute credited!).
      2. P0-2: Interruption right after `Popen` returns handle while `spawn_state=="start_outcome_unknown"`
         STILL invokes `kill_pg_fn(proc, pgid=proc.pid)` for BOTH SGLang and driver handles!
      3. P0-3: Bounded abort drain starts at FIRST fault on NORMALLY REGISTERED workers waiting on
         an event + sibling raising (NEVER blocking inside `ThreadPoolExecutor.__exit__` or
         `as_completed`) across Independent, Forked, Stage E cell batch, and Stage D!
      4. P0-4: Worker liveness is kept strictly separate from LLM call counts (`(1, 1, 0)` when
         blocked in evaluation after 1st generation, NOT `(2, 1, 1)`!), AND late forked/Stage E
         completion reconciles ONCE per stable `job_id` with settled counts & token totals (`250`
         prompt tokens after Turn 2!) without advancing `_ordered_reveal_ledger`!
      5. P0-5: Two-session interleaving in `IsolatedAppWorldPool`: pending callback entering
         `_PROCESS_OUTSTANDING_CALLBACKS` between B's step 0 and step 1 (or before `eval_and_close_session`)
         raises `PoolUnavailableError` (NEVER producing `status="ok"`!) while `abort_session` cleanup runs!
      6. P0-6: Stage D conflicting complete-JSON trailing suffix (`tgc_pass=1` vs worker `tgc_pass=0`)
         is NEVER promoted before full-row comparison; recovery truncates the conflicting suffix and
         records `tgc_pass=0` once in both `done_map` and JSONL!
      7. P0-7: Stage E rejects disk-vs-receipt cardinality mismatch (`16 cells/1 wave` vs `72 cells/5 waves`),
         rejects duplicate reveal coordinates `[[[0,0,0]], [[0,0,1]]]` at both v2 validation and
         agreement helper, serializes forked integer `unaccounted_started_workers=(0,)` into
         `stage_e_live_audit_smoke.json` without `TypeError`, and reports `p1_executed=True,
         p1_committed=True, post_p1_watermark_probe_succeeded=False` when post-P1 watermark probe fails!
    """
    import ast as _ast
    import datetime as _dt
    import hashlib as _hashlib
    import subprocess as _sp
    import threading as _threading
    import time as _time
    from decimal import Decimal

    import gateaudit.appworld_pool as _awp_34
    import gateaudit.live_sglang as _ls_34
    import scripts.h100_driver as _h100_drv
    from gateaudit.appworld_pool import PoolUnavailableError, TaskDescriptor
    from gateaudit.forking import LLMResponse
    from gateaudit.harnesses import HarnessConfig
    from gateaudit.live_sglang import (
        SGLangAppWorldBackend,
        compute_revealed_cell_reference_agreement_from_waves,
        inspect_stage_e_reveal_commit_record_disk,
        run_parallel_forked_cohort,
        run_parallel_independent_cohort,
    )
    from gateaudit.spend_guard import (
        apply_post_run_billing_compliance,
        compute_spend_guard_code_sha256,
        execute_spend_authority_op,
        loads_json_exact_adverse_merge,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    class _MockVol34:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

    auth34 = compute_spend_guard_code_sha256()
    rates_34 = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }

    def _raw_sum_34(metered_s: str, eph_s: str, credits_s: str) -> Dict[str, Any]:
        return {
            "metered_cost": metered_s,
            "billed_cost": "0",
            "adjustments": {
                "credits": f"-{credits_s}",
                "plan_cost": "0",
                "free_storage": "0",
                "network_egress_allowance": "0",
            },
            "metered_cost_breakdown": {
                "ephemeral_apps": eph_s,
                "deployed_apps": "0",
                "volumes": "0",
                "network_egress": "0",
                "llm_tokens": "0",
            },
        }

    # --- 1. P0-1A: Field-order-independent duplicate `object_id` across compliance, authority & replay ---
    t0_34 = _dt.datetime(2026, 11, 25, 1, 0, 0, tzinfo=_dt.timezone.utc)
    raw_pre_34 = _raw_sum_34("16.03", "16.03245807", "16.03")
    raw_post_34 = _raw_sum_34("16.93", "16.93245807", "16.93")
    b_pre_34 = parse_and_validate_modal_billing(raw_pre_34, rates_34, platform_timeout_s=6840, now_utc=t0_34)
    b_pre_34["queried_started_utc"] = "2026-11-25T01:00:00Z"
    b_pre_34["queried_utc"] = "2026-11-25T01:00:00Z"
    b_post_34, b_err_34 = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_34,
        summary_started_utc="2026-11-25T02:05:00Z",
        summary_queried_utc="2026-11-25T02:05:01Z",
        rates_obj=rates_34,
    )
    assert b_err_34 is None and b_post_34 is not None

    dup_oid_other_first = (
        '[{"object_id": "ap-other", "object_id": "ap-r34-1", '
        '"interval_start": "2026-11-25T01:00:00", "resource": "H100", "cost": "12.00"}]'
    )
    dup_oid_target_first = (
        '[{"object_id": "ap-r34-1", "object_id": "ap-other", '
        '"interval_start": "2026-11-25T01:00:00", "resource": "H100", "cost": "12.00"}]'
    )
    for ord_lbl, raw_rep_txt in (("other_first", dup_oid_other_first), ("target_first", dup_oid_target_first)):
        parsed_adv = loads_json_exact_adverse_merge(raw_rep_txt)
        res_oid: Dict[str, Any] = {}
        obs_oid = apply_post_run_billing_compliance(
            res_oid,
            billing_pre=b_pre_34, billing_post=b_post_34, billing_error=None,
            observed_cost="0.90", auth_projected_max_usd="8.9536",
            app_id="ap-r34-1",
            run_started_utc="2026-11-25T01:00:00Z", run_finished_utc="2026-11-25T01:10:00Z",
            resource_window_started_utc="2026-11-25T01:00:00Z", resource_window_finished_utc="2026-11-25T01:10:00Z",
            billing_report_rows=parsed_adv,
            billing_report_error="Duplicate JSON key detected: 'object_id'",
            container_min_cost_usd="0.7854",
            cumulative_committed_before_usd="0", cumulative_budget_ceiling_usd="11.50",
        )
        assert obs_oid == Decimal("12"), f"{ord_lbl}: expected $12 exposure, got {obs_oid}"
        assert res_oid["budget_ceiling_exceeded"] is True
        assert res_oid["billing_compliance_status"] == "hold_cumulative_budget_ceiling_exceeded"
        assert res_oid["billing_attributed_qualifying_compute_cost_exact"] is None

        # Authority settlement + later clean $0.90 replay MUST retain $12 HOLD (never re-clear)!
        gr_oid = tmp_path / f"sg_r34_oid_{ord_lbl}"
        lp_oid = gr_oid / "account_spend_ledger.json"
        vol_oid = _MockVol34()
        execute_spend_authority_op(vol=vol_oid, guard_root=gr_oid, account_ledger=lp_oid, authority_sha=auth34, op="bootstrap", now_utc=t0_34)
        st_oid = execute_spend_authority_op(vol=vol_oid, guard_root=gr_oid, account_ledger=lp_oid, authority_sha=auth34, op="status", now_utc=t0_34)
        execute_spend_authority_op(
            vol=vol_oid, guard_root=gr_oid, account_ledger=lp_oid, authority_sha=auth34, op="reserve",
            attempt_id=f"pd_r34_{ord_lbl}", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="13.96754193", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token=f"tok_r34_{ord_lbl}_1234567890",
            expected_authority_code_sha256=auth34,
            billing_pre_queried_utc="2026-11-25T01:00:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st_oid["ledger_state_sha256"],
            billing_pre_raw_summary=raw_pre_34, billing_pre_rates=rates_34, now_utc=t0_34,
        )
        execute_spend_authority_op(
            vol=vol_oid, guard_root=gr_oid, account_ledger=lp_oid, authority_sha=auth34, op="claim",
            attempt_id=f"pd_r34_{ord_lbl}", ticket_token=f"tok_r34_{ord_lbl}_1234567890",
            mode="path_d_pilot", max_allocation_minutes=114, expected_authority_code_sha256=auth34,
            modal_app_id="ap-r34-1", now_utc=t0_34,
        )
        write_volume_terminal_marker(gr_oid, f"pd_r34_{ord_lbl}", {
            "version": "gateaudit_terminal_marker_v2",
            "attempt_id": f"pd_r34_{ord_lbl}", "mode": "path_d_pilot", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T01:00:00Z", "terminal_utc": "2026-11-25T01:10:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 600_000_000_000, "pre_commit_container_s": 600.0,
            "fatal_error": None, "modal_app_id": "ap-r34-1",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        rec_oid = execute_spend_authority_op(
            vol=vol_oid, guard_root=gr_oid, account_ledger=lp_oid, authority_sha=auth34, op="reconcile",
            attempt_id=f"pd_r34_{ord_lbl}", requested_status="completed_ok", observed_cost_usd="8.9536",
            expected_authority_code_sha256=auth34,
            billing_status="hold_unverifiable_post_run_billing",
            billing_evidence={
                "attempt_id": f"pd_r34_{ord_lbl}", "app_id": "ap-r34-1",
                "billing_pre": b_pre_34, "billing_post": b_post_34, "billing_error": None,
                "billing_report_rows": parsed_adv,
                "billing_report_error": "Duplicate JSON key detected: 'object_id'",
                "run_started_utc": "2026-11-25T01:00:00Z", "run_finished_utc": "2026-11-25T01:10:00Z",
                "resource_window_started_utc": "2026-11-25T01:00:00Z", "resource_window_finished_utc": "2026-11-25T01:10:00Z",
                "container_min_cost_usd": "0.7854", "post_commit_container_ns": 600_000_000_000,
            },
            now_utc=_dt.datetime(2026, 11, 25, 2, 6, 0, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec_oid["billing_status"] == "hold_cumulative_budget_ceiling_exceeded"
        assert Decimal(rec_oid["reconciled_cost_usd_exact"]) == Decimal("12")
        assert rec_oid.get("billing_posted_attributed_cost_exact") is None
        assert Decimal(rec_oid["billing_unresolved_allocation_exposure_exact"]) >= Decimal("12")
        # Attempting to re-clear with a clean $0.90 report MUST be refused!
        with pytest.raises(RuntimeError):
            execute_spend_authority_op(
                vol=vol_oid, guard_root=gr_oid, account_ledger=lp_oid, authority_sha=auth34, op="reconcile",
                attempt_id=f"pd_r34_{ord_lbl}", requested_status="completed_ok", observed_cost_usd="0.90",
                expected_authority_code_sha256=auth34,
                billing_status="verified_zero_billed_attributed_credit_only",
                billing_evidence={
                    "attempt_id": f"pd_r34_{ord_lbl}", "app_id": "ap-r34-1",
                    "billing_pre": b_pre_34, "billing_post": b_post_34, "billing_error": None,
                    "billing_report_rows": [
                        {"object_id": "ap-r34-1", "interval_start": "2026-11-25T01:00:00", "resource": "H100", "cost": "0.70"},
                        {"object_id": "ap-r34-1", "interval_start": "2026-11-25T01:00:00", "resource": "CPU", "cost": "0.10"},
                        {"object_id": "ap-r34-1", "interval_start": "2026-11-25T01:00:00", "resource": "Memory", "cost": "0.10"},
                    ],
                    "billing_report_error": None,
                    "run_started_utc": "2026-11-25T01:00:00Z", "run_finished_utc": "2026-11-25T01:10:00Z",
                    "resource_window_started_utc": "2026-11-25T01:00:00Z", "resource_window_finished_utc": "2026-11-25T01:10:00Z",
                    "container_min_cost_usd": "0.7854", "post_commit_container_ns": 600_000_000_000,
                },
                now_utc=_dt.datetime(2026, 11, 25, 2, 7, 0, tzinfo=_dt.timezone.utc),
            )

    # --- 1B. P0-1B: Repeated identical malformed rows retain $6 (NOT $12 over-cap!) ---
    for m_lbl, dup_mal_rows in (
        (
            "bad_iv_dup6",
            [
                {"object_id": "ap-r34-m", "interval_start": "invalid-time", "resource": "H100", "cost": "6"},
                {"object_id": "ap-r34-m", "interval_start": "invalid-time", "resource": "H100", "cost": "6"},
            ],
        ),
        (
            "missing_res_dup6",
            [
                {"object_id": "ap-r34-m", "interval_start": "2026-11-25T01:00:00", "cost": "6"},
                {"object_id": "ap-r34-m", "interval_start": "2026-11-25T01:00:00", "cost": "6"},
            ],
        ),
    ):
        res_mal: Dict[str, Any] = {}
        obs_mal = apply_post_run_billing_compliance(
            res_mal,
            billing_pre=b_pre_34, billing_post=b_post_34, billing_error=None,
            observed_cost="0.90", auth_projected_max_usd="8.9536",
            app_id="ap-r34-m",
            run_started_utc="2026-11-25T01:00:00Z", run_finished_utc="2026-11-25T01:10:00Z",
            resource_window_started_utc="2026-11-25T01:00:00Z", resource_window_finished_utc="2026-11-25T01:10:00Z",
            billing_report_rows=dup_mal_rows, billing_report_error=None,
            container_min_cost_usd="0.7854",
            cumulative_committed_before_usd="0", cumulative_budget_ceiling_usd="11.50",
        )
        assert res_mal["billing_report_adverse_exposure_exact"] == "6", f"{m_lbl}: identical copies MUST NOT double-count!"
        assert obs_mal == Decimal("8.9536")
        assert res_mal["budget_ceiling_exceeded"] is False
        assert res_mal["billing_compliance_status"] == "hold_unverifiable_post_run_billing"
        assert res_mal["billing_attributed_qualifying_compute_cost_exact"] == "0"

        gr_m = tmp_path / f"sg_r34_{m_lbl}"
        lp_m = gr_m / "account_spend_ledger.json"
        vol_m = _MockVol34()
        execute_spend_authority_op(vol=vol_m, guard_root=gr_m, account_ledger=lp_m, authority_sha=auth34, op="bootstrap", now_utc=t0_34)
        st_m = execute_spend_authority_op(vol=vol_m, guard_root=gr_m, account_ledger=lp_m, authority_sha=auth34, op="status", now_utc=t0_34)
        execute_spend_authority_op(
            vol=vol_m, guard_root=gr_m, account_ledger=lp_m, authority_sha=auth34, op="reserve",
            attempt_id=f"pd_r34_{m_lbl}", mode="path_d_pilot", max_allocation_minutes=114,
            remaining_free_credit_usd="13.96754193", caller_budget_cap_usd=11.50,
            observed_all_in_rate_usd_hr="4.7124", ticket_token=f"tok_r34_{m_lbl}_1234567890",
            expected_authority_code_sha256=auth34,
            billing_pre_queried_utc="2026-11-25T01:00:00Z", billing_pre_cycle_month="2026-11",
            billing_pre_ledger_state_sha256=st_m["ledger_state_sha256"],
            billing_pre_raw_summary=raw_pre_34, billing_pre_rates=rates_34, now_utc=t0_34,
        )
        execute_spend_authority_op(
            vol=vol_m, guard_root=gr_m, account_ledger=lp_m, authority_sha=auth34, op="claim",
            attempt_id=f"pd_r34_{m_lbl}", ticket_token=f"tok_r34_{m_lbl}_1234567890",
            mode="path_d_pilot", max_allocation_minutes=114, expected_authority_code_sha256=auth34,
            modal_app_id="ap-r34-m", now_utc=t0_34,
        )
        write_volume_terminal_marker(gr_m, f"pd_r34_{m_lbl}", {
            "version": "gateaudit_terminal_marker_v2",
            "attempt_id": f"pd_r34_{m_lbl}", "mode": "path_d_pilot", "owner_claimed": True,
            "alloc_start_utc": "2026-11-25T01:00:00Z", "terminal_utc": "2026-11-25T01:10:00Z",
            "ok": True, "driver_rc": 0, "driver_timed_out": False, "final_summary_present": True,
            "pre_commit_container_ns": 600_000_000_000, "pre_commit_container_s": 600.0,
            "fatal_error": None, "modal_app_id": "ap-r34-m",
            "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
        })
        rec_m = execute_spend_authority_op(
            vol=vol_m, guard_root=gr_m, account_ledger=lp_m, authority_sha=auth34, op="reconcile",
            attempt_id=f"pd_r34_{m_lbl}", requested_status="completed_ok", observed_cost_usd="8.9536",
            expected_authority_code_sha256=auth34,
            billing_status="hold_unverifiable_post_run_billing",
            billing_evidence={
                "attempt_id": f"pd_r34_{m_lbl}", "app_id": "ap-r34-m",
                "billing_pre": b_pre_34, "billing_post": b_post_34, "billing_error": None,
                "billing_report_rows": dup_mal_rows, "billing_report_error": None,
                "run_started_utc": "2026-11-25T01:00:00Z", "run_finished_utc": "2026-11-25T01:10:00Z",
                "resource_window_started_utc": "2026-11-25T01:00:00Z", "resource_window_finished_utc": "2026-11-25T01:10:00Z",
                "container_min_cost_usd": "0.7854", "post_commit_container_ns": 600_000_000_000,
            },
            now_utc=_dt.datetime(2026, 11, 25, 2, 6, 0, tzinfo=_dt.timezone.utc),
        )["reconciliation"]
        assert rec_m["billing_status"] == "hold_unverifiable_post_run_billing"
        assert rec_m["reconciled_cost_usd_exact"] == "8.9536"
        assert rec_m["billing_posted_attributed_cost_exact"] == "0"
        assert Decimal(rec_m["billing_unresolved_allocation_exposure_exact"]) == Decimal("6")

    # --- 2. P0-2: Handle already assigned while `spawn_state=="start_outcome_unknown"` MUST invoke teardown! ---
    mp_src_34 = (pathlib.Path(__file__).resolve().parent.parent / "scripts" / "modal_pilot.py").read_text(encoding="utf-8")
    mp_ast_34 = _ast.parse(mp_src_34)
    fn_nodes_34 = [n for n in mp_ast_34.body if isinstance(n, _ast.FunctionDef) and n.name == "_finalize_subprocess_teardown"]
    mp_ns_34: Dict[str, Any] = {"subprocess": _sp, "Any": Any}
    exec(compile(_ast.Module(body=fn_nodes_34, type_ignores=[]), "modal_pilot_teardown_34", "exec"), mp_ns_34)
    _fin_sub_34 = mp_ns_34["_finalize_subprocess_teardown"]

    class _FakeProc34:
        def __init__(self, pid: int) -> None:
            self.pid = pid

    class _FakeWD34:
        spawn_state = "start_outcome_unknown"
        last_proc = _FakeProc34(4343)
        last_pgid = None

    kill_calls_34: List[Tuple[int, Optional[int]]] = []

    def _rec_kill_ok(proc: Any, *, pgid: Optional[int] = None, **_kw: Any) -> bool:
        kill_calls_34.append((int(proc.pid), pgid))
        return True

    sgl_p_34 = _FakeProc34(4242)
    d_ok, s_ok, t_e = _fin_sub_34(
        ticket_claimed=True,
        driver_spawn_state="start_outcome_unknown",
        driver_watchdog=_FakeWD34(),
        driver_pg_verified_dead=False,
        sgl_spawn_state="start_outcome_unknown",
        sgl_proc=sgl_p_34,
        sgl_pgid=None,
        sglang_pg_verified_dead=False,
        teardown_error=None,
        kill_pg_fn=_rec_kill_ok,
    )
    assert kill_calls_34 == [(4343, 4343), (4242, 4242)], f"Available handles MUST be killed even before state update: {kill_calls_34}"
    assert d_ok is True and s_ok is True and t_e is None

    # If kill returns False (unverified exit), MUST retain False + teardown_error!
    d_fail, s_fail, t_e_fail = _fin_sub_34(
        ticket_claimed=True,
        driver_spawn_state="not_attempted",
        driver_watchdog=None,
        driver_pg_verified_dead=False,
        sgl_spawn_state="start_outcome_unknown",
        sgl_proc=sgl_p_34,
        sgl_pgid=None,
        sglang_pg_verified_dead=False,
        teardown_error=None,
        kill_pg_fn=lambda *_a, **_kw: False,
    )
    assert d_fail is True and s_fail is False and t_e_fail is not None and "kill_sglang_pg" in t_e_fail

    # --- 3 & 4. P0-3 (normally registered waiting worker + sibling fault, NO executor hang!) &
    #            P0-4 (exact scoped counts `(1,1,0)` when blocked outside generation + settled forked tokens `250`!) ---
    tok_34 = MockTestTokenizer()
    t_34_1 = TaskDescriptor("fam34_1", "fam34", "dev", 1, "do task 1")
    t_34_2 = TaskDescriptor("fam34_2", "fam34", "dev", 2, "do task 2")
    h_34_0 = HarnessConfig(
        name="S0", strategy="full_history", max_steps=4, max_context_tokens=512,
        max_generation_tokens=64, temperature=0.0, top_p=1.0, decode_seed=42, system_prompt="sys0",
    )
    h_34_1 = HarnessConfig(
        name="S1", strategy="full_history", max_steps=4, max_context_tokens=512,
        max_generation_tokens=64, temperature=0.0, top_p=1.0, decode_seed=42, system_prompt="sys1",
    )

    # (3A + 4A) Stage E cell batch: REGISTERED Worker (0,0) finishes Turn-1 generation `(1,1,0)` and
    # blocks INSIDE pool evaluation (outside generation!) on `eval_block_ev`, while REGISTERED
    # Worker (0,1) raises `RuntimeError("sibling_registered_boom")`!
    eval_entered_ev = _threading.Event()
    eval_release_ev = _threading.Event()
    orig_mono_34 = _ls_34.time.monotonic
    armed_34e = [False]
    ticks_34e = [0]

    def _adv_mono_34e() -> float:
        base = orig_mono_34()
        if armed_34e[0]:
            ticks_34e[0] += 1
            return base + ticks_34e[0] * 100.0
        return base

    cli_34e = _ls_34.SGLangHTTPClient("http://127.0.0.1:9", tokenizer=tok_34, request_timeout_s=5.0)

    def _gen_34e(
        token_ids: Tuple[int, ...],
        rendered_text: str,
        max_generation_tokens: int,
        temperature: float,
        top_p: float,
        decode_seed: int,
        branch_name: str = "",
        **_kw: Any,
    ) -> LLMResponse:
        if branch_name == "S1":
            assert eval_entered_ev.wait(timeout=5.0)
            armed_34e[0] = True
            raise RuntimeError("sibling_registered_boom")
        out_txt = "TASK_COMPLETE"
        out_ids = tuple(out_txt.encode("utf-8"))
        return LLMResponse(
            assistant_text=out_txt, action_code=None,
            prompt_tokens=100, completion_tokens=len(out_ids),
            kv_cached_tokens=0, simulated_or_wall_ms=1.0, completion_token_ids=out_ids,
        )

    cli_34e.generate_from_token_ids = _gen_34e  # type: ignore[method-assign]

    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_34e:
        orig_ris_34e = pool_34e.run_interactive_session

        def _blocking_eval_ris(*a: Any, **kw: Any) -> Any:
            res_ev = orig_ris_34e(*a, **kw)
            exp_n = str(kw.get("experiment_name", ""))
            if "_0_0" in exp_n:
                eval_entered_ev.set()
                eval_release_ev.wait(timeout=10.0)
            return res_ev

        pool_34e.run_interactive_session = _blocking_eval_ris  # type: ignore[method-assign]
        be_34e = SGLangAppWorldBackend(
            pool=pool_34e, tokenizer=tok_34, llm_client=cli_34e,
            full_harnesses=(h_34_0, h_34_1), p1_harnesses=(h_34_0, h_34_1),
            step_timeout_s=100_000.0, task_timeout_s=200_000.0,
            checkpoint_path=tmp_path / "r34_e.jsonl",
            reveal_ledger_path=tmp_path / "r34_e_rev.json",
            failed_wave_work_path=tmp_path / "r34_e_fw.jsonl",
        )
        be_34e.begin_cohort_run("r34_3a4a", (t_34_1,), expected_num_candidates=2)
        t_call0 = orig_mono_34()
        try:
            _ls_34.time.monotonic = _adv_mono_34e  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="sibling_registered_boom") as exc_34e:
                be_34e.execute_cell_batch((t_34_1,), [(0, 0), (0, 1)])
        finally:
            _ls_34.time.monotonic = orig_mono_34  # type: ignore[assignment]
        elapsed_abort_s = orig_mono_34() - t_call0
        assert elapsed_abort_s < 4.0, f"MUST NOT block inside executor join while registered sibling waits (took {elapsed_abort_s:.2f}s)!"
        assert not eval_release_ev.is_set()
        assert getattr(exc_34e.value, "unaccounted_started_workers", None) == ((0, 0),)
        fw_34e = be_34e.failed_wave_physical_work()
        active_recs_34e = [r for r in fw_34e if r.get("status") == "worker_still_active_at_abort"]
        assert len(active_recs_34e) == 1
        ar0 = active_recs_34e[0]
        assert ar0["worker_still_active"] is True
        assert ar0["has_unknown_llm_usage"] is True
        # P0-4: Blocked in evaluation after its only generation -> MUST report `(1, 1, 0)` NOT `(2, 1, 1)`!
        assert ar0["llm_calls_issued"] == 1
        assert ar0["llm_calls_completed"] == 1
        assert ar0["llm_calls_outstanding"] == 0
        assert ar0["completed_prompt_tokens"] == 100
        assert ar0["job_id"] == "0:0"
        eval_release_ev.set()
        for _ in range(50):
            if any(r.get("late_completion_reconciled") is True for r in be_34e.failed_wave_physical_work()):
                break
            _time.sleep(0.02)
        assert any(r.get("late_completion_reconciled") is True and r.get("job_id") == "0:0" for r in be_34e.failed_wave_physical_work())
        assert be_34e.ordered_reveal_ledger() == ()

    # (3B + 4B) Forked route inside `SGLangAppWorldBackend.run_full_forked_cohort`:
    # REGISTERED branch for task 0 completes Turn 1 (`prompt_tokens=100`), pauses on Turn 2 (`prompt_tokens=150`
    # -> total `250`), while REGISTERED branch for task 1 raises! Releasing task 0 MUST settle `250`
    # prompt tokens in BOTH `late_reconciled_telemetry` AND `backend.failed_wave_physical_work()`!
    fk_pause_ev = _threading.Event()
    fk_release_ev = _threading.Event()
    armed_34f = [False]
    ticks_34f = [0]

    def _adv_mono_34f() -> float:
        base = orig_mono_34()
        if armed_34f[0]:
            ticks_34f[0] += 1
            return base + ticks_34f[0] * 100.0
        return base

    cli_34f = _ls_34.SGLangHTTPClient("http://127.0.0.1:9", tokenizer=tok_34, request_timeout_s=5.0)
    t0_calls = [0]

    def _gen_34f(
        token_ids: Tuple[int, ...],
        rendered_text: str,
        max_generation_tokens: int,
        temperature: float,
        top_p: float,
        decode_seed: int,
        task_id: str = "",
        **_kw: Any,
    ) -> LLMResponse:
        if task_id == "fam34_2":
            assert fk_pause_ev.wait(timeout=5.0)
            armed_34f[0] = True
            raise RuntimeError("fork_sibling_registered_boom")
        t0_calls[0] += 1
        if t0_calls[0] == 1:
            out1 = "```python\nx = 1\n```"
            ids1 = tuple(out1.encode("utf-8"))
            return LLMResponse(
                assistant_text=out1, action_code="x = 1",
                prompt_tokens=100, completion_tokens=len(ids1),
                kv_cached_tokens=0, simulated_or_wall_ms=1.0, completion_token_ids=ids1,
            )
        fk_pause_ev.set()
        fk_release_ev.wait(timeout=10.0)
        out2 = "TASK_COMPLETE"
        ids2 = tuple(out2.encode("utf-8"))
        return LLMResponse(
            assistant_text=out2, action_code=None,
            prompt_tokens=150, completion_tokens=len(ids2),
            kv_cached_tokens=50, simulated_or_wall_ms=1.0, completion_token_ids=ids2,
        )

    cli_34f.generate_from_token_ids = _gen_34f  # type: ignore[method-assign]
    h_34_0b = HarnessConfig(
        name="S1_same", strategy="full_history", max_steps=4, max_context_tokens=512,
        max_generation_tokens=64, temperature=0.0, top_p=1.0, decode_seed=42, system_prompt="sys0",
    )
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=2.0) as pool_34f:
        be_34f = SGLangAppWorldBackend(
            pool=pool_34f, tokenizer=tok_34, llm_client=cli_34f,
            full_harnesses=(h_34_0, h_34_0b), p1_harnesses=(h_34_0, h_34_0b),
            step_timeout_s=100_000.0, task_timeout_s=200_000.0,
            reveal_ledger_path=tmp_path / "r34_fk_rev.json",
            failed_wave_work_path=tmp_path / "r34_fk_fw.jsonl",
        )
        be_34f.begin_cohort_run("r34_fk", (t_34_1, t_34_2), expected_num_candidates=2)
        t_fk0 = orig_mono_34()
        try:
            _ls_34.time.monotonic = _adv_mono_34f  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="fork_sibling_registered_boom") as exc_34f:
                be_34f.run_full_forked_cohort((t_34_1, t_34_2), tie_ranks=(0, 1), b_cells=4)
        finally:
            _ls_34.time.monotonic = orig_mono_34  # type: ignore[assignment]
        assert (orig_mono_34() - t_fk0) < 4.0, "Forked controller MUST NOT block in executor join on registered sibling!"
        assert getattr(exc_34f.value, "unaccounted_started_workers", ()) == (0,)
        fw_fk_pre = be_34f.failed_wave_physical_work()
        assert any(
            r.get("status") == "worker_still_active_at_abort" and r.get("completed_prompt_tokens") == 100
            for r in fw_fk_pre
        ), f"Expected initial abort receipt with 100 prompt tokens, got {fw_fk_pre}"
        # Release worker: settled late record MUST carry 250 prompt tokens in BOTH exception & backend receipts!
        fk_release_ev.set()
        late_fk_list = getattr(exc_34f.value, "late_reconciled_telemetry", [])
        for _ in range(50):
            if len(late_fk_list) >= 1 and any(
                r.get("late_completion_reconciled") is True for r in be_34f.failed_wave_physical_work()
            ):
                break
            _time.sleep(0.02)
        assert len(late_fk_list) == 1
        assert late_fk_list[0]["job_id"] == 0
        assert late_fk_list[0]["completed_prompt_tokens_total"] == 250
        assert late_fk_list[0]["llm_calls_completed"] == 2
        fw_fk_late = [r for r in be_34f.failed_wave_physical_work() if r.get("late_completion_reconciled") is True]
        assert len(fw_fk_late) == 1
        assert fw_fk_late[0]["job_id"] == 0
        assert fw_fk_late[0]["completed_prompt_tokens"] == 250
        assert fw_fk_late[0]["llm_calls_completed"] == 2
        assert fw_fk_late[0]["worker_still_active"] is False
        assert be_34f.ordered_reveal_ledger() == ()

    # --- 5. P0-5: Two-session interleaving — pending callback entering between B's step 0 and step 1 ---
    class _StillAliveThr34:
        def is_alive(self) -> bool:
            return True

        def join(self, timeout: Optional[float] = None) -> None:
            pass

    a_pending_entry = (_StillAliveThr34(), "exp_a", "fam34_1", _time.monotonic(), _threading.Event(), False)
    with IsolatedAppWorldPool(num_workers=2, backend="local_sqlite", callback_drain_timeout_s=0.05) as pool_5:
        b_calls = [0]

        def _b_cb(step_idx: int, _last_out: str, _last_ok: bool) -> Optional[str]:
            b_calls[0] += 1
            if step_idx == 1:
                return "x = 1"
            return None

        # Inject A's still-running callback into `_PROCESS_OUTSTANDING_CALLBACKS` right after B's step 0!
        orig_send_5 = pool_5._send_if_no_outstanding_callbacks
        injected_5 = [False]

        def _inject_after_step0(slot: Any, req: Dict[str, Any]) -> None:
            orig_send_5(slot, req)
            if req.get("cmd") == "step_session" and not injected_5[0]:
                injected_5[0] = True
                with _awp_34._PROCESS_CB_LOCK:
                    _awp_34._PROCESS_OUTSTANDING_CALLBACKS.append(a_pending_entry)

        pool_5._send_if_no_outstanding_callbacks = _inject_after_step0  # type: ignore[method-assign]
        try:
            with pytest.raises(PoolUnavailableError, match="callback thread"):
                pool_5.run_interactive_session(
                    slot_index=0, task_id=t_34_2.task_id, experiment_name="exp_b", step_callback=_b_cb,
                    max_steps=4, step_timeout_s=5.0, receive_step_status=True, task_timeout_s=15.0,
                )
            assert b_calls[0] == 1, "B's second callback MUST NOT execute once A's pending callback is in registry!"
        finally:
            pool_5._send_if_no_outstanding_callbacks = orig_send_5  # type: ignore[method-assign]
            with _awp_34._PROCESS_CB_LOCK:
                while a_pending_entry in _awp_34._PROCESS_OUTSTANDING_CALLBACKS:
                    _awp_34._PROCESS_OUTSTANDING_CALLBACKS.remove(a_pending_entry)

        # Also verify pending callback entering right before `eval_and_close_session` blocks `status="ok"`!
        def _b_cb_done(_step_idx: int, _last_out: str, _last_ok: bool) -> Optional[str]:
            with _awp_34._PROCESS_CB_LOCK:
                _awp_34._PROCESS_OUTSTANDING_CALLBACKS.append(a_pending_entry)
            return None

        try:
            with pytest.raises(PoolUnavailableError, match="callback thread"):
                pool_5.run_interactive_session(
                    slot_index=0, task_id=t_34_2.task_id, experiment_name="exp_b2", step_callback=_b_cb_done,
                    max_steps=4, step_timeout_s=5.0, receive_step_status=True, task_timeout_s=15.0,
                )
        finally:
            with _awp_34._PROCESS_CB_LOCK:
                while a_pending_entry in _awp_34._PROCESS_OUTSTANDING_CALLBACKS:
                    _awp_34._PROCESS_OUTSTANDING_CALLBACKS.remove(a_pending_entry)

    # --- 6. P0-6: Stage D conflicting complete-JSON suffix (`tgc_pass=1` vs worker `tgc_pass=0`) ---
    d_out_34 = tmp_path / "r34_stage_d_conflict_suffix"
    orig_append_34 = _h100_drv._append_jsonl
    conflict_injected = [False]
    worker_true_rec: List[Dict[str, Any]] = []

    def _inject_conflicting_suffix(path: pathlib.Path, obj: Mapping[str, Any]) -> None:
        if path.name == "stage_d_p1_cells.jsonl" and not conflict_injected[0]:
            conflict_injected[0] = True
            worker_true_rec.append(dict(obj))
            bad_obj = dict(obj)
            bad_obj["tgc_pass"] = 1 - int(obj["tgc_pass"])  # flip 0 -> 1!
            orig_append_34(path, bad_obj)
            raise KeyboardInterrupt("ki_after_conflicting_valid_suffix")
        orig_append_34(path, obj)

    with _LocalMockSGLangServer(lambda _i, _s: ("TASK_COMPLETE", 0)) as srv_34d:
        try:
            _h100_drv._append_jsonl = _inject_conflicting_suffix  # type: ignore[assignment]
            with pytest.raises(KeyboardInterrupt, match="ki_after_conflicting_valid_suffix"):
                _run_path_d_pilot(
                    model_dir=tmp_path, appworld_root=tmp_path, sglang_url=srv_34d.base_url,
                    out_dir=d_out_34, num_workers=2, step_timeout_s=5.0, task_timeout_s=15.0,
                    regime="A_same_oracle_deterministic", image_tag="test-local",
                    deadline_epoch=None, anchor_phase1b_dir=None, amendment_id="S2-R1-PATH-D",
                    pool_backend="local_sqlite", use_mock_tokenizer=True,
                )
        finally:
            _h100_drv._append_jsonl = orig_append_34  # type: ignore[assignment]
    assert len(worker_true_rec) == 1
    p1_rows_34 = [
        json.loads(ln)
        for ln in (d_out_34 / "stage_d_p1_cells.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    k_target = (worker_true_rec[0]["task_id"], worker_true_rec[0]["candidate"])
    matched_34 = [r for r in p1_rows_34 if (r["task_id"], r["candidate"]) == k_target]
    assert len(matched_34) == 1
    assert matched_34[0]["tgc_pass"] == worker_true_rec[0]["tgc_pass"], (
        "Conflicting complete-JSON suffix MUST be truncated and replaced by validated worker result!"
    )

    # --- 7. P0-7: Stage E cardinality check, duplicate reveal rejection, forked int worker ID, & P1 watermark ---
    # (7B) Duplicate reveal coordinates `[[[0,0,0]], [[0,0,1]]]` rejected at BOTH agreement helper & v2 validator!
    dup_agree = compute_revealed_cell_reference_agreement_from_waves([[[0, 0, 0]], [[0, 0, 1]]], {(0, 0): 1})
    assert dup_agree["available"] is False and dup_agree["all_matched"] is None
    dup_rev_p = tmp_path / "r34_dup_rev.json"
    dup_rev_p.write_text(
        json.dumps({
            "schema_version": "stage_e_reveal_commit_v2",
            "waves": [[[0, 0, 0]], [[0, 0, 1]]],
            "committed_wave_count": 2,
            "p1_committed": False,
            "committed_checkpoint_bytes": 0,
            "committed_checkpoint_sha256": None,
        }),
        encoding="utf-8",
    )
    st_dup, rec_dup, err_dup = inspect_stage_e_reveal_commit_record_disk(dup_rev_p)
    assert st_dup == "indeterminate" and rec_dup is None and err_dup is not None and "duplicate" in err_dup.lower()

    class _DummyFlush34:
        def verify_flush_with_sentinel(self, _tok: Any) -> Dict[str, Any]:
            return {"ok": True}

    orig_rscp_34 = _h100_drv.run_sealed_cohort_policy
    ref_34 = {(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 1}

    with IsolatedAppWorldPool(num_workers=1, backend="local_sqlite", callback_drain_timeout_s=1.0) as pool_7:
        # (7A) Disk has 1 wave / 2 cells while receipt claims 5 waves / 72 cells -> MUST refuse `measured`!
        e_out_7a = tmp_path / "r34_e_card_mismatch"
        e_out_7a.mkdir()

        class _BigRec7A:
            cohort_id = "dev_path_d_smoke_blk1"
            policy_arm = "fixed_lazy_row"
            stage0_action = "fixed_lazy_row"
            final_action = "fixed_lazy_row"
            winner = 0
            oracle_correct_vs_cohort_winner = True
            winner_cohort_tgc = 1.0
            p1_matrix_sha256 = None
            paid_cells = 72
            paid_tasks = 18
            paid_waves = 5
            early_certificate = False
            stage0_wall_ms = 1.0
            stage1_wall_ms = 1.0
            p1_reported_ms = 0.0
            execution_reported_ms = 10.0
            controller_wall_ms = 12.0
            route_commit_sha256 = "c" * 64

        def _sim_7a(**_kw: Any) -> Any:
            chk_b = (
                json.dumps({"task_index": 0, "candidate": 0, "tgc_pass": 1}) + "\n"
                + json.dumps({"task_index": 0, "candidate": 1, "tgc_pass": 1}) + "\n"
            ).encode("utf-8")
            (e_out_7a / "stage_e_live_audit_cells.jsonl").write_bytes(chk_b)
            (e_out_7a / "stage_e_ordered_reveal_ledger.json").write_text(
                json.dumps({
                    "schema_version": "stage_e_reveal_commit_v2",
                    "waves": [[[0, 0, 1], [0, 1, 1]]],
                    "committed_wave_count": 1,
                    "p1_committed": False,
                    "committed_checkpoint_bytes": len(chk_b),
                    "committed_checkpoint_sha256": _hashlib.sha256(chk_b).hexdigest(),
                }),
                encoding="utf-8",
            )
            return _BigRec7A()

        try:
            _h100_drv.run_sealed_cohort_policy = _sim_7a  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="disagrees with returned cohort receipt"):
                _h100_drv.run_stage_e_live_smoke(
                    smoke_tasks=(t_34_1, t_34_2), ref_outcomes=ref_34,
                    cal_source="none_fixed_lazy_row_no_target_model", smoke_policy_arm="fixed_lazy_row",
                    sel=None, pool=pool_7, tok=tok_34, client=_DummyFlush34(),  # type: ignore[arg-type]
                    regime="A_same_oracle_deterministic", s_full_h=(h_34_0, h_34_1), s_p1_h=(h_34_0, h_34_1),
                    step_timeout_s=5.0, task_timeout_s=15.0, out_dir=e_out_7a,
                    config_sha="a" * 64, expected_digest_kind="local_sqlite_v1",
                )
        finally:
            _h100_drv.run_sealed_cohort_policy = orig_rscp_34  # type: ignore[assignment]
        smoke_7a = json.loads((e_out_7a / "stage_e_live_audit_smoke.json").read_text(encoding="utf-8"))
        assert smoke_7a["status"] == "execution_failed"

        # (7C) Forked integer `unaccounted_started_workers=(0,)` MUST serialize cleanly and write smoke receipt!
        e_out_7c = tmp_path / "r34_e_fork_int_wid"
        e_out_7c.mkdir()

        def _sim_7c(**_kw: Any) -> Any:
            err_fk = RuntimeError("forked_wave_aborted_with_int_wid")
            err_fk.unaccounted_started_workers = (0,)  # type: ignore[attr-defined]
            raise err_fk

        try:
            _h100_drv.run_sealed_cohort_policy = _sim_7c  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="forked_wave_aborted_with_int_wid"):
                _h100_drv.run_stage_e_live_smoke(
                    smoke_tasks=(t_34_1, t_34_2), ref_outcomes=ref_34,
                    cal_source="none_fixed_lazy_row_no_target_model", smoke_policy_arm="fixed_lazy_row",
                    sel=None, pool=pool_7, tok=tok_34, client=_DummyFlush34(),  # type: ignore[arg-type]
                    regime="A_same_oracle_deterministic", s_full_h=(h_34_0, h_34_1), s_p1_h=(h_34_0, h_34_1),
                    step_timeout_s=5.0, task_timeout_s=15.0, out_dir=e_out_7c,
                    config_sha="a" * 64, expected_digest_kind="local_sqlite_v1",
                )
        finally:
            _h100_drv.run_sealed_cohort_policy = orig_rscp_34  # type: ignore[assignment]
        smoke_7c = json.loads((e_out_7c / "stage_e_live_audit_smoke.json").read_text(encoding="utf-8"))
        assert smoke_7c["status"] == "execution_failed"
        assert smoke_7c["unaccounted_started_workers"] == [{"kind": "branch_job", "job_id": 0}]

        # (7D) Post-P1 watermark probe failure AFTER P1 commits MUST report `p1_executed=True` & `p1_committed=True`!
        e_out_7d = tmp_path / "r34_e_p1_watermark_fail"
        e_out_7d.mkdir()
        cli_7d = _ls_34.SGLangHTTPClient("http://127.0.0.1:9", tokenizer=tok_34, request_timeout_s=5.0)

        def _gen_7d(token_ids: Tuple[int, ...], *_a: Any, **_kw: Any) -> LLMResponse:
            out_t = "TASK_COMPLETE"
            ids_t = tuple(out_t.encode("utf-8"))
            return LLMResponse(
                assistant_text=out_t, action_code=None,
                prompt_tokens=len(token_ids), completion_tokens=len(ids_t),
                kv_cached_tokens=0, simulated_or_wall_ms=1.0, completion_token_ids=ids_t,
            )

        def _raw_fail_wm(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("watermark_probe_http_500")

        cli_7d.generate_from_token_ids = _gen_7d  # type: ignore[method-assign]
        cli_7d.generate_raw_from_token_ids = _raw_fail_wm  # type: ignore[method-assign]
        be_7d = SGLangAppWorldBackend(
            pool=pool_7, tokenizer=tok_34, llm_client=cli_7d,
            full_harnesses=(h_34_0, h_34_1), p1_harnesses=(h_34_0, h_34_1),
            checkpoint_path=e_out_7d / "stage_e_live_audit_cells.jsonl",
            reveal_ledger_path=e_out_7d / "stage_e_ordered_reveal_ledger.json",
        )
        be_7d.begin_cohort_run("r34_7d", (t_34_1,), expected_num_candidates=2)
        with pytest.raises(RuntimeError, match="watermark_probe_http_500"):
            be_7d.run_p1_proxy((t_34_1,))
        diag_7d = be_7d.residency_diagnostics()
        assert diag_7d["p1_executed"] is True, "Committed P1 MUST report p1_executed=True even if watermark probe fails!"
        assert diag_7d["p1_committed"] is True
        assert diag_7d["post_p1_watermark_probe_succeeded"] is False


def test_s2_r36_closed_hour_reservation_hold_settlement_and_migration(tmp_path: pathlib.Path) -> None:
    """
    Verify closed-hour settlement of temporary open-hour reservation holds (`hold_unposted_or_unattributable_post_run_billing`)
    down to authority-verified provider invoices AND explicit migrated prior authority provenance (`MIGRATED_PRIOR_AUTHORITY_CODE_SHA256`),
    while preserving strict monotonicity on already-verified rows, hard holds, unverified stops, and under-reported caller costs.
    """
    import datetime as _dt
    from decimal import Decimal as _Dec
    from gateaudit.spend_guard import (
        MIGRATED_PRIOR_AUTHORITY_CODE_SHA256,
        bootstrap_spend_ledger,
        compute_ledger_state_sha256,
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    class _DummyVol:
        def __init__(self) -> None:
            self.reloads = 0
            self.commits = 0

        def reload(self) -> None:
            self.reloads += 1

        def commit(self) -> None:
            self.commits += 1

    old_auth = "8e6d80e9b0c7101ddb7cafada8af5f5580e1ee1be1f04240dc2eddaee22e033b"
    assert old_auth in MIGRATED_PRIOR_AUTHORITY_CODE_SHA256
    new_auth = "c" * 64
    unmigrated_auth = "d" * 64

    gr = tmp_path / "guard_r36"
    lp = gr / "account_spend_ledger.json"
    vol = _DummyVol()
    bootstrap_spend_ledger(guard_root=gr, ledger_path=lp)
    st0 = execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=old_auth, op="status"
    )
    rev0 = st0["ledger_state_sha256"]

    raw_rates = {"gpu_hour_cost_h100": "3.95000", "cpu_hour_cost": "0.04730", "mem_gib_hour_cost": "0.00800"}
    raw_pre = {
        "metered_cost": "16.18575584",
        "billed_cost": "0E-8",
        "adjustments": {
            "reservation_adjustment": "-0E-8",
            "free_storage": "-0.09359099",
            "credits": "-16.08000000",
            "network_egress_allowance": "-0.01216485",
            "plan_cost": "0E-8",
        },
        "metered_cost_breakdown": {
            "volumes": "0.09359099",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216485",
            "ephemeral_apps": "16.04834172",
            "deployed_apps": "0.03228831",
        },
    }
    b_pre = parse_and_validate_modal_billing(
        summary_obj=raw_pre,
        rates_obj=raw_rates,
        platform_timeout_s=6840,
        summary_started_utc=_dt.datetime(2026, 11, 26, 22, 25, 34, tzinfo=_dt.timezone.utc),
        now_utc=_dt.datetime(2026, 11, 26, 22, 25, 35, tzinfo=_dt.timezone.utc),
        enforce_free_credit_policy=True,
    )
    t_res = _dt.datetime(2026, 11, 26, 22, 25, 36, tzinfo=_dt.timezone.utc)
    att1 = "path_d_r36_att1"
    tok1 = "tok_r36_attempt1_secret_1234"
    execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=old_auth, op="reserve",
        attempt_id=att1, mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd=b_pre["remaining_free_credit_exact"],
        caller_budget_cap_usd=11.5, observed_all_in_rate_usd_hr="4.7124",
        ticket_token=tok1, expected_authority_code_sha256=old_auth,
        billing_pre_queried_utc="2026-11-26T22:25:34Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev0, billing_pre_raw_summary=raw_pre,
        billing_pre_rates=raw_rates, now_utc=t_res,
    )
    # Claiming an old_auth ticket under new_auth MUST still fail closed!
    with pytest.raises(RuntimeError, match="authority_code_sha256|mismatch"):
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=new_auth, op="claim",
            attempt_id=att1, mode="path_d_pilot", max_allocation_minutes=114,
            ticket_token=tok1, expected_authority_code_sha256=new_auth,
            modal_app_id="ap-att1", now_utc=_dt.datetime(2026, 11, 26, 22, 25, 44, tzinfo=_dt.timezone.utc),
        )
    # Claim normally under old_auth
    execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=old_auth, op="claim",
        attempt_id=att1, mode="path_d_pilot", max_allocation_minutes=114,
        ticket_token=tok1, expected_authority_code_sha256=old_auth,
        modal_app_id="ap-att1", now_utc=_dt.datetime(2026, 11, 26, 22, 25, 44, tzinfo=_dt.timezone.utc),
    )
    # Reconciling a still-claimed (non-finalized) old_auth row under new_auth MUST fail closed!
    with pytest.raises(RuntimeError, match="RECONCILE REFUSED: stored attempt authority_code_sha256"):
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=new_auth, op="reconcile",
            attempt_id=att1, requested_status="failed_verified_stopped", observed_cost_usd="8.9536",
            expected_authority_code_sha256=new_auth,
            billing_status="hold_unposted_or_unattributable_post_run_billing",
            now_utc=_dt.datetime(2026, 11, 26, 22, 28, 29, tzinfo=_dt.timezone.utc),
        )
    # Write v2 owner terminal marker and finalize Attempt #1 during open UTC hour under old_auth
    write_volume_terminal_marker(gr, att1, {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": att1, "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-26T22:25:43Z", "terminal_utc": "2026-11-26T22:28:21Z",
        "ok": False, "driver_rc": 1, "driver_timed_out": False, "final_summary_present": False,
        "pre_commit_container_ns": 157968219370, "pre_commit_container_s": 157.96821937,
        "fatal_error": None, "modal_app_id": "ap-att1",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    raw_post_open = {
        "metered_cost": "16.33575605",
        "billed_cost": "0E-8",
        "adjustments": {
            "reservation_adjustment": "-0E-8",
            "free_storage": "-0.09359099",
            "credits": "-16.23000000",
            "network_egress_allowance": "-0.01216506",
            "plan_cost": "0E-8",
        },
        "metered_cost_breakdown": {
            "volumes": "0.09359099",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216506",
            "ephemeral_apps": "16.20018595",
            "deployed_apps": "0.03336357",
        },
    }
    b_post_open, err_open = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_open,
        rates_obj=raw_rates,
        summary_started_utc="2026-11-26T22:28:23Z",
        summary_queried_utc="2026-11-26T22:28:24Z",
    )
    assert err_open is None and b_post_open is not None
    rec_open = execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=old_auth, op="reconcile",
        attempt_id=att1, requested_status="failed_verified_stopped", observed_cost_usd="8.9536",
        expected_authority_code_sha256=old_auth,
        billing_status="hold_unposted_or_unattributable_post_run_billing",
        billing_evidence={
            "attempt_id": att1, "app_id": "ap-att1", "billing_pre": b_pre, "billing_post": b_post_open,
            "billing_report_rows": [], "run_started_utc": "2026-11-26T22:25:37Z",
            "run_finished_utc": "2026-11-26T22:28:23Z", "resource_window_started_utc": "2026-11-26T22:25:43Z",
            "resource_window_finished_utc": "2026-11-26T22:28:21Z",
            "container_min_cost_usd": "0.209035750147147", "post_commit_container_ns": 159691176583,
        },
        now_utc=_dt.datetime(2026, 11, 26, 22, 28, 29, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_open["status"] == "failed_verified_stopped"
    assert rec_open["billing_status"] == "hold_unposted_or_unattributable_post_run_billing"
    assert rec_open["reconciled_cost_usd"] == 8.9536

    # Closed-hour billing evidence matching live Modal report for Attempt #1
    raw_post_closed = {
        "metered_cost": "16.42575605",
        "billed_cost": "0E-8",
        "adjustments": {
            "reservation_adjustment": "-0E-8",
            "free_storage": "-0.09359099",
            "credits": "-16.32000000",
            "network_egress_allowance": "-0.01216506",
            "plan_cost": "0E-8",
        },
        "metered_cost_breakdown": {
            "volumes": "0.09359099",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216506",
            "ephemeral_apps": "16.28266973",
            "deployed_apps": "0.03540660",
        },
    }
    b_post_closed, err_cl = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_closed,
        rates_obj=raw_rates,
        summary_started_utc="2026-11-26T23:03:15Z",
        summary_queried_utc="2026-11-26T23:03:16Z",
    )
    assert err_cl is None and b_post_closed is not None
    closed_rows = [
        {"object_id": "ap-att1", "interval_start": "2026-11-26T22:00:00", "resource": "Network Egress", "cost": "2.1E-7"},
        {"object_id": "ap-att1", "interval_start": "2026-11-26T22:00:00", "resource": "H100", "cost": "0.18652869"},
        {"object_id": "ap-att1", "interval_start": "2026-11-26T22:00:00", "resource": "Memory", "cost": "0.01813342"},
        {"object_id": "ap-att1", "interval_start": "2026-11-26T22:00:00", "resource": "CPU", "cost": "0.01786898"},
    ]
    ev_closed = {
        "attempt_id": att1, "app_id": "ap-att1", "billing_pre": b_pre, "billing_post": b_post_closed,
        "billing_report_rows": closed_rows, "run_started_utc": "2026-11-26T22:25:37Z",
        "run_finished_utc": "2026-11-26T22:28:23Z", "resource_window_started_utc": "2026-11-26T22:25:43Z",
        "resource_window_finished_utc": "2026-11-26T22:28:21Z",
        "container_min_cost_usd": "0.209035750147147", "post_commit_container_ns": 159691176583,
    }
    # Under-reported caller cost ($0.10 < posted $0.22253109) MUST STILL BE REFUSED!
    with pytest.raises(RuntimeError, match="refusing lower replay cost"):
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=new_auth, op="reconcile",
            attempt_id=att1, requested_status="failed_verified_stopped", observed_cost_usd="0.10",
            expected_authority_code_sha256=new_auth,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_closed,
            now_utc=_dt.datetime(2026, 11, 26, 23, 3, 20, tzinfo=_dt.timezone.utc),
        )
    # Before UTC hour closes (with a non-future 22:58:55Z snapshot), settling down MUST STILL BE REFUSED and keep $8.9536!
    b_post_preclose, err_pc = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_closed,
        rates_obj=raw_rates,
        summary_started_utc="2026-11-26T22:58:55Z",
        summary_queried_utc="2026-11-26T22:58:56Z",
    )
    assert err_pc is None and b_post_preclose is not None
    ev_preclose = dict(ev_closed, billing_post=b_post_preclose)
    with pytest.raises(RuntimeError, match="refusing lower replay cost|cannot clear"):
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=new_auth, op="reconcile",
            attempt_id=att1, requested_status="failed_verified_stopped", observed_cost_usd="0.24000021",
            expected_authority_code_sha256=new_auth,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_preclose,
            now_utc=_dt.datetime(2026, 11, 26, 22, 59, 0, tzinfo=_dt.timezone.utc),
        )
    # After UTC hour closes, upgraded new_auth cleanly settles migrated old_auth Attempt #1 from $8.9536 -> $0.24000021 ($0.2401)!
    rec_settled = execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=new_auth, op="reconcile",
        attempt_id=att1, requested_status="failed_verified_stopped", observed_cost_usd="0.24000021",
        expected_authority_code_sha256=new_auth,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence=ev_closed,
        now_utc=_dt.datetime(2026, 11, 26, 23, 3, 20, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_settled["billing_status"] == "verified_zero_billed_attributed_credit_only"
    assert rec_settled["billing_authority_verified"] is True
    assert rec_settled["reconciled_cost_usd"] == 0.2401
    assert _Dec(rec_settled["reconciled_cost_usd_exact"]) == _Dec("0.24000021")
    assert _Dec(rec_settled["billing_posted_attributed_cost_exact"]) == _Dec("0.22253109")
    assert _Dec(rec_settled["billing_unresolved_allocation_exposure_exact"]) == _Dec("0")
    assert rec_settled["authority_code_sha256"] == old_auth
    assert rec_settled["billing_settled_by_authority_code_sha256"] == new_auth
    assert rec_settled["cumulative_committed_usd"] == 0.2401

    # Once ALREADY verified, lowering replay cost ($0.23 < $0.24000021) MUST fail closed!
    with pytest.raises(RuntimeError, match="refusing lower replay cost"):
        execute_spend_authority_op(
            vol=vol, guard_root=gr, account_ledger=lp, authority_sha=new_auth, op="reconcile",
            attempt_id=att1, requested_status="failed_verified_stopped", observed_cost_usd="0.23",
            expected_authority_code_sha256=new_auth,
            billing_status="verified_zero_billed_attributed_credit_only",
            billing_evidence=ev_closed,
            now_utc=_dt.datetime(2026, 11, 26, 23, 3, 25, tzinfo=_dt.timezone.utc),
        )

    # Attempt #2 can now cleanly reserve a full 114-min ($8.9536) slot under new_auth within $11.50 cumulative cap!
    st1 = execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=new_auth, op="status"
    )
    rev1 = st1["ledger_state_sha256"]
    assert rev1 == compute_ledger_state_sha256(st1["ledger"])
    b_pre2 = parse_and_validate_modal_billing(
        summary_obj=raw_post_closed,
        rates_obj=raw_rates,
        platform_timeout_s=6840,
        summary_started_utc=_dt.datetime(2026, 11, 26, 23, 5, 0, tzinfo=_dt.timezone.utc),
        now_utc=_dt.datetime(2026, 11, 26, 23, 5, 1, tzinfo=_dt.timezone.utc),
        enforce_free_credit_policy=True,
    )
    res2 = execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=new_auth, op="reserve",
        attempt_id="path_d_r36_att2", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd=b_pre2["remaining_free_credit_exact"],
        caller_budget_cap_usd=11.5, observed_all_in_rate_usd_hr="4.7124",
        ticket_token="tok_r36_attempt2_secret_5678", expected_authority_code_sha256=new_auth,
        billing_pre_queried_utc="2026-11-26T23:05:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev1, billing_pre_raw_summary=raw_post_closed,
        billing_pre_rates=raw_rates,
        now_utc=_dt.datetime(2026, 11, 26, 23, 5, 5, tzinfo=_dt.timezone.utc),
    )
    assert res2["projected_max_usd"] == 8.9536
    assert _Dec(res2["cumulative_committed_before_usd"]) == _Dec("0.2401")

    # Non-migrated prior authority SHA MUST STILL be rejected on reconcile!
    gr_nm = tmp_path / "guard_r36_nm"
    lp_nm = gr_nm / "account_spend_ledger.json"
    bootstrap_spend_ledger(guard_root=gr_nm, ledger_path=lp_nm)
    rev_nm = execute_spend_authority_op(
        vol=vol, guard_root=gr_nm, account_ledger=lp_nm, authority_sha=unmigrated_auth, op="status"
    )["ledger_state_sha256"]
    execute_spend_authority_op(
        vol=vol, guard_root=gr_nm, account_ledger=lp_nm, authority_sha=unmigrated_auth, op="reserve",
        attempt_id="att_nm", mode="path_d_pilot", max_allocation_minutes=114,
        remaining_free_credit_usd=b_pre["remaining_free_credit_exact"],
        caller_budget_cap_usd=11.5, observed_all_in_rate_usd_hr="4.7124",
        ticket_token="tok_nm_secret_12345678", expected_authority_code_sha256=unmigrated_auth,
        billing_pre_queried_utc="2026-11-26T22:25:34Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev_nm, billing_pre_raw_summary=raw_pre,
        billing_pre_rates=raw_rates, now_utc=t_res,
    )
    execute_spend_authority_op(
        vol=vol, guard_root=gr_nm, account_ledger=lp_nm, authority_sha=unmigrated_auth, op="claim",
        attempt_id="att_nm", mode="path_d_pilot", max_allocation_minutes=114,
        ticket_token="tok_nm_secret_12345678", expected_authority_code_sha256=unmigrated_auth,
        modal_app_id="ap-nm", now_utc=_dt.datetime(2026, 11, 26, 22, 25, 44, tzinfo=_dt.timezone.utc),
    )
    write_volume_terminal_marker(gr_nm, "att_nm", {
        "version": "gateaudit_terminal_marker_v2",
        "attempt_id": "att_nm", "mode": "path_d_pilot", "owner_claimed": True,
        "alloc_start_utc": "2026-11-26T22:25:43Z", "terminal_utc": "2026-11-26T22:28:21Z",
        "ok": False, "driver_rc": 1, "driver_timed_out": False, "final_summary_present": False,
        "pre_commit_container_ns": 157968219370, "pre_commit_container_s": 157.96821937,
        "fatal_error": None, "modal_app_id": "ap-nm",
        "driver_pg_verified_dead": True, "sglang_pg_verified_dead": True, "teardown_error": None,
    })
    execute_spend_authority_op(
        vol=vol, guard_root=gr_nm, account_ledger=lp_nm, authority_sha=unmigrated_auth, op="reconcile",
        attempt_id="att_nm", requested_status="failed_verified_stopped", observed_cost_usd="8.9536",
        expected_authority_code_sha256=unmigrated_auth,
        billing_status="hold_unposted_or_unattributable_post_run_billing",
        now_utc=_dt.datetime(2026, 11, 26, 22, 28, 29, tzinfo=_dt.timezone.utc),
    )
    with pytest.raises(RuntimeError, match="RECONCILE REFUSED: stored attempt authority_code_sha256"):
        execute_spend_authority_op(
            vol=vol, guard_root=gr_nm, account_ledger=lp_nm, authority_sha=new_auth, op="reconcile",
            attempt_id="att_nm", requested_status="failed_verified_stopped", observed_cost_usd="8.9536",
            expected_authority_code_sha256=new_auth,
            billing_status="hold_unposted_or_unattributable_post_run_billing",
            now_utc=_dt.datetime(2026, 11, 26, 23, 3, 20, tzinfo=_dt.timezone.utc),
        )


def test_s2_r37_path_e_prefix_invariance_spend_guard_and_end_to_end_driver(tmp_path: pathlib.Path) -> None:
    """
    S2-R37/S2-R38 pre-launch verification for `S2-R2-PATH-E`:
      1. `make_path_e_harnesses`: multi-step prefix invariance between `mode="p1"` (`K=8`) and `mode="full"` (`40`)
         across all 4 scaffold harnesses (`R0–R3`), plus 4 distinct Turn-1 scaffold prompts.
      2. Spend guard & full authority lifecycle (`bootstrap -> reserve -> check_claim_admissible -> claim -> marker -> reconcile`)
         for `mode="path_e_pilot"` (`82m` -> `4920s` -> `$6.44028` -> `$6.4403`), fitting inside `$11.50` cumulative
         ceiling (`$4.9402 + $6.4403 = $11.3805 <= $11.50`) and `$8.97` remaining free Modal credits, plus `"073bfbc9..."`
         in `MIGRATED_PRIOR_AUTHORITY_CODE_SHA256`.
      3. End-to-end `_run_path_e_pilot` on `local_sqlite` with mock SGLang server: executes Stage B,
         Stage D calibration (`6` families = `18` tasks), and Stage E disjoint evaluation (`6` families = `18` tasks:
         `E0` Full Reference, `E2` live `atomic_cell_cpps_hc`, `E1` Prospective Selector with `p1_halting_gated=True`,
         `E3` Row Poll), verifying `0` halting invariance mismatches and `100%` revealed-cell reference agreement!
    """
    import datetime as _dt
    from decimal import Decimal as _Dec
    import pathlib as _pl

    from gateaudit.appworld_pool import make_synthetic_appworld_split
    from gateaudit.harnesses import HarnessContextBuilder, MockTestTokenizer
    from gateaudit.live_sglang import make_path_e_harnesses
    from gateaudit.spend_guard import (
        HARD_MAX_PATH_D_BUDGET_USD,
        HARD_MAX_PATH_E_ALLOC_MIN,
        MIGRATED_PRIOR_AUTHORITY_CODE_SHA256,
        REQUIRED_PATH_E_AMENDMENT_ID,
        compute_authoritative_exposure_exact,
        compute_spend_guard_code_sha256,
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        validate_launch_limits,
        write_volume_terminal_marker,
    )
    from scripts.h100_driver import (
        _run_path_e_pilot,
        verify_path_e_cpu_manifest,
        verify_path_e_turn1_prefix_structure,
    )

    # --- 1. Multi-step causal prefix invariance on R0-R3 (steps 1..8) ---
    tok = MockTestTokenizer()
    r_full = make_path_e_harnesses(mode="full", full_max_steps=40, p1_max_steps=8)
    r_p1 = make_path_e_harnesses(mode="p1", full_max_steps=40, p1_max_steps=8)
    assert [h.name for h in r_full] == [
        "R0_anchor_v3",
        "R1_schema_first",
        "R2_decompose_plan",
        "R3_verify_guard",
    ]
    dev_tasks = make_synthetic_appworld_split("dev")
    t1_map = verify_path_e_turn1_prefix_structure(dev_tasks, r_full, r_p1, tok)
    assert len(t1_map) == 57
    for h_f, h_p in zip(r_full, r_p1):
        bf = HarnessContextBuilder(h_f, "t_inv", "Solve task X", tok)
        bp = HarnessContextBuilder(h_p, "t_inv", "Solve task X", tok)
        for step in range(1, 9):
            pf = bf.build_next_prompt()
            pp = bp.build_next_prompt()
            assert not pf.is_terminal and not pp.is_terminal
            assert pf.token_ids == pp.token_ids, f"Prefix diverged at step {step} on {h_f.name}!"
            bf.record_turn(step, f"<think>s{step}</think>\n```python\nx={step}\n```", f"out_{step}_" + ("Z" * 20))
            bp.record_turn(step, f"<think>s{step}</think>\n```python\nx={step}\n```", f"out_{step}_" + ("Z" * 20))
        # Step 9: p1 hits max_steps=8 while full continues!
        assert bp.build_next_prompt().is_terminal is True
        assert bf.build_next_prompt().is_terminal is False

    # --- 2. Spend guard limits, exact exposure quote, AND full ledger lifecycle for Path E ---
    assert "073bfbc96a0e59cb3349c4ec05b4360c86342433ea24f0789bee2e4ae1bdaad4" in MIGRATED_PRIOR_AUTHORITY_CODE_SHA256
    mins_ok, bud_ok = validate_launch_limits(
        mode="path_e_pilot",
        max_allocation_minutes=HARD_MAX_PATH_E_ALLOC_MIN,
        max_budget_usd=HARD_MAX_PATH_D_BUDGET_USD,
        num_workers=8,
        regime="A_same_oracle_deterministic",
        amendment_id=REQUIRED_PATH_E_AMENDMENT_ID,
    )
    assert mins_ok == 82 and bud_ok == 11.50
    to_s, rate_d, exact_q, ceil_q = compute_authoritative_exposure_exact("path_e_pilot", "4.7124")
    assert to_s == 4920 and rate_d == _Dec("4.7124")
    assert exact_q == _Dec("6.44028") and ceil_q == _Dec("6.4403")
    # Fits strictly inside $11.50 ledger cap ($4.9402 settled + $6.4403 = $11.3805) AND $8.97 free credits!
    assert _Dec("4.9402") + ceil_q == _Dec("11.3805") <= _Dec("11.50")
    assert ceil_q <= _Dec("8.97")
    with pytest.raises(ValueError, match="exceeds immutable ceiling 82"):
        validate_launch_limits(
            mode="path_e_pilot", max_allocation_minutes=83, max_budget_usd=11.50,
            num_workers=8, regime="A_same_oracle_deterministic", amendment_id=REQUIRED_PATH_E_AMENDMENT_ID,
        )
    with pytest.raises(ValueError, match="Path E requires amendment_id"):
        validate_launch_limits(
            mode="path_e_pilot", max_allocation_minutes=82, max_budget_usd=11.50,
            num_workers=8, regime="A_same_oracle_deterministic", amendment_id="S2-R1-PATH-D",
        )

    class _DummyVol:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

    vol_pe = _DummyVol()
    gr_pe = tmp_path / "pe_guard"
    lp_pe = gr_pe / "account_ledger.json"
    auth_pe = compute_spend_guard_code_sha256(
        _pl.Path(__file__).resolve().parents[1] / "scripts" / "spend_authority.py"
    )
    t_pe0 = _dt.datetime(2026, 11, 27, 8, 45, 0, tzinfo=_dt.timezone.utc)
    st_pe0 = execute_spend_authority_op(
        vol=vol_pe, guard_root=gr_pe, account_ledger=lp_pe, authority_sha=auth_pe, op="bootstrap"
    )
    rev_pe0 = st_pe0["ledger_state_sha256"]
    raw_rates_pe = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }
    raw_pre_pe = {
        "metered_cost": "21.13575584",
        "billed_cost": "0E-8",
        "adjustments": {
            "reservation_adjustment": "-0E-8",
            "free_storage": "-0.09359099",
            "credits": "-21.03000000",
            "network_egress_allowance": "-0.01216485",
            "plan_cost": "0E-8",
        },
        "metered_cost_breakdown": {
            "volumes": "0.09359099",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216485",
            "ephemeral_apps": "20.99834172",
            "deployed_apps": "0.03165828",
        },
    }
    b_pre_pe = parse_and_validate_modal_billing(
        summary_obj=raw_pre_pe,
        rates_obj=raw_rates_pe,
        platform_timeout_s=4920,
        summary_started_utc=_dt.datetime(2026, 11, 27, 8, 44, 50, tzinfo=_dt.timezone.utc),
        now_utc=_dt.datetime(2026, 11, 27, 8, 44, 55, tzinfo=_dt.timezone.utc),
        enforce_free_credit_policy=True,
    )
    tok_pe = "tok_path_e_r38_secret_12345678"
    res_pe = execute_spend_authority_op(
        vol=vol_pe,
        guard_root=gr_pe,
        account_ledger=lp_pe,
        authority_sha=auth_pe,
        op="reserve",
        attempt_id="path_e_pilot_v1_test",
        mode="path_e_pilot",
        max_allocation_minutes=82,
        num_workers=8,
        regime="A_same_oracle_deterministic",
        amendment_id=REQUIRED_PATH_E_AMENDMENT_ID,
        remaining_free_credit_usd=b_pre_pe["remaining_free_credit_exact"],
        caller_budget_cap_usd=11.50,
        observed_all_in_rate_usd_hr="4.7124",
        ticket_token=tok_pe,
        expected_authority_code_sha256=auth_pe,
        billing_pre_queried_utc="2026-11-27T08:44:50Z",
        billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev_pe0,
        billing_pre_raw_summary=raw_pre_pe,
        billing_pre_rates=raw_rates_pe,
        now_utc=t_pe0,
    )
    assert res_pe["projected_max_usd"] == 6.4403
    adm_pe = execute_spend_authority_op(
        vol=vol_pe,
        guard_root=gr_pe,
        account_ledger=lp_pe,
        authority_sha=auth_pe,
        op="check_claim_admissible",
        attempt_id="path_e_pilot_v1_test",
        mode="path_e_pilot",
        max_allocation_minutes=82,
        ticket_token=tok_pe,
        expected_authority_code_sha256=auth_pe,
        now_utc=t_pe0 + _dt.timedelta(seconds=5),
    )
    assert adm_pe["op"] == "check_claim_admissible" and "admissibility" in adm_pe
    clm_pe = execute_spend_authority_op(
        vol=vol_pe,
        guard_root=gr_pe,
        account_ledger=lp_pe,
        authority_sha=auth_pe,
        op="claim",
        attempt_id="path_e_pilot_v1_test",
        mode="path_e_pilot",
        max_allocation_minutes=82,
        ticket_token=tok_pe,
        expected_authority_code_sha256=auth_pe,
        modal_app_id="ap-pathetest123",
        now_utc=t_pe0 + _dt.timedelta(seconds=10),
    )
    assert clm_pe["op"] == "claim" and "ticket" in clm_pe
    write_volume_terminal_marker(
        gr_pe,
        "path_e_pilot_v1_test",
        {
            "version": "gateaudit_terminal_marker_v2",
            "attempt_id": "path_e_pilot_v1_test",
            "mode": "path_e_pilot",
            "owner_claimed": True,
            "alloc_start_utc": "2026-11-27T08:45:10Z",
            "terminal_utc": "2026-11-27T09:45:10Z",
            "ok": True,
            "driver_rc": 0,
            "driver_timed_out": False,
            "final_summary_present": True,
            "fatal_error": None,
            "modal_app_id": "ap-pathetest123",
            "driver_pg_verified_dead": True,
            "sglang_pg_verified_dead": True,
            "teardown_error": None,
            "pre_commit_container_ns": 3600 * 10**9,
            "pre_commit_container_s": 3600.0,
        },
    )
    raw_post_pe = {
        "metered_cost": "25.84815584",
        "billed_cost": "0E-8",
        "adjustments": {
            "reservation_adjustment": "-0E-8",
            "free_storage": "-0.09359099",
            "credits": "-25.74000000",
            "network_egress_allowance": "-0.01216485",
            "plan_cost": "0E-8",
        },
        "metered_cost_breakdown": {
            "volumes": "0.09359099",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216485",
            "ephemeral_apps": "25.71074172",
            "deployed_apps": "0.03165828",
        },
    }
    b_post_pe, err_pe = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post_pe,
        rates_obj=raw_rates_pe,
        summary_started_utc="2026-11-27T10:05:00Z",
        summary_queried_utc="2026-11-27T10:05:01Z",
    )
    assert err_pe is None and b_post_pe is not None
    rows_pe = [
        {"object_id": "ap-pathetest123", "interval_start": "2026-11-27T08:00:00", "resource": "H100", "cost": "0.9875"},
        {"object_id": "ap-pathetest123", "interval_start": "2026-11-27T08:00:00", "resource": "CPU", "cost": "0.0946"},
        {"object_id": "ap-pathetest123", "interval_start": "2026-11-27T08:00:00", "resource": "Memory", "cost": "0.0960"},
        {"object_id": "ap-pathetest123", "interval_start": "2026-11-27T09:00:00", "resource": "H100", "cost": "2.9625"},
        {"object_id": "ap-pathetest123", "interval_start": "2026-11-27T09:00:00", "resource": "CPU", "cost": "0.2838"},
        {"object_id": "ap-pathetest123", "interval_start": "2026-11-27T09:00:00", "resource": "Memory", "cost": "0.2880"},
    ]
    rec_pe = execute_spend_authority_op(
        vol=vol_pe,
        guard_root=gr_pe,
        account_ledger=lp_pe,
        authority_sha=auth_pe,
        op="reconcile",
        attempt_id="path_e_pilot_v1_test",
        requested_status="completed_ok",
        observed_cost_usd="4.7200",
        expected_authority_code_sha256=auth_pe,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence={
            "attempt_id": "path_e_pilot_v1_test",
            "app_id": "ap-pathetest123",
            "billing_pre": b_pre_pe,
            "billing_post": b_post_pe,
            "billing_report_rows": rows_pe,
            "run_started_utc": "2026-11-27T08:45:05Z",
            "run_finished_utc": "2026-11-27T09:45:12Z",
            "resource_window_started_utc": "2026-11-27T08:45:10Z",
            "resource_window_finished_utc": "2026-11-27T09:45:10Z",
            "container_min_cost_usd": "4.7124",
            "post_commit_container_ns": 3600 * 10**9,
        },
        now_utc=_dt.datetime(2026, 11, 27, 10, 5, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_pe["status"] == "completed_ok"
    assert rec_pe["billing_status"] == "verified_zero_billed_attributed_credit_only"
    assert rec_pe["billing_authority_verified"] is True

    verify_path_e_cpu_manifest(
        amendment_id=REQUIRED_PATH_E_AMENDMENT_ID,
        regime="A_same_oracle_deterministic",
        num_workers=8,
        anchor_phase1b_dir=None,
    )

    # --- 3. End-to-end `_run_path_e_pilot` on `local_sqlite` ---
    def _pe_policy(in_ids: Tuple[int, ...], sp: Dict[str, Any]) -> Tuple[str, int]:
        dec = bytes(in_ids).decode("utf-8", errors="ignore")
        if "GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1" in dec:
            return "READY", 0
        nt = dec.count("<tool_response>")
        is_schema = "API-Schema-First Discovery" in dec
        is_decomp = "Sub-Goal Decomposition" in dec
        is_verify = "Pre-Action State-Check" in dec
        import re as _re
        m_tid = _re.search(r"dev_fam_(\d+)", dec)
        fam_num = int(m_tid.group(1)) if m_tid else 0
        if is_verify:
            if nt == 0:
                if fam_num % 6 == 0:
                    return "<think>v</think>\n```python\napi_set('status', 'done:' + TASK_ID)\n```", 0
                return "<think>v</think>\n```python\nprint('miss')\n```", 0
            return "<think>done</think>\nTASK_COMPLETE", 0
        if is_decomp:
            if nt == 0:
                if fam_num % 4 == 0:
                    return "<think>d</think>\n```python\napi_set('status', 'done:' + TASK_ID)\n```", 0
                return "<think>d</think>\n```python\nprint('miss')\n```", 0
            return "<think>done</think>\nTASK_COMPLETE", 0
        if is_schema:
            # R1_schema_first wins cleanly: solves 4 out of 5 families within 2 steps, and solves fam % 5 == 0 at step 10 (> K=8!)
            need_steps = 10 if (fam_num % 5 == 0) else 1
            if nt < need_steps - 1:
                return f"<think>s{nt}</think>\n```python\nprint('s_{nt}')\n```", 0
            if nt == need_steps - 1:
                if fam_num % 5 != 4:
                    return "<think>solve</think>\n```python\napi_set('status', 'done:' + TASK_ID)\n```", 0
                return "<think>miss</think>\n```python\nprint('miss')\n```", 0
            return "<think>done</think>\nTASK_COMPLETE", 0
        # R0_anchor_v3: solves fam % 3 == 0 in 2 steps
        if nt == 0:
            if fam_num % 3 == 0:
                return "<think>r0</think>\n```python\napi_set('status', 'done:' + TASK_ID)\n```", 0
            return "<think>r0</think>\n```python\nprint('explore')\n```", 0
        return "<think>done</think>\nTASK_COMPLETE", 0

    with _LocalMockSGLangServer(_pe_policy) as srv:
        out_pe = tmp_path / "path_e_out"
        out_pe.mkdir()
        summary = _run_path_e_pilot(
            model_dir=tmp_path,
            appworld_root=tmp_path,
            sglang_url=srv.base_url,
            out_dir=out_pe,
            num_workers=8,
            step_timeout_s=30.0,
            task_timeout_s=60.0,
            regime="A_same_oracle_deterministic",
            image_tag="test",
            deadline_epoch=None,
            anchor_phase1b_dir=None,
            amendment_id=REQUIRED_PATH_E_AMENDMENT_ID,
            pool_backend="local_sqlite",
            use_mock_tokenizer=True,
        )
        assert summary["mode"] == "path_e_pilot"
        assert summary["stage_d_calibration_6fam"]["cal_task_count"] == 18
        assert summary["stage_d_calibration_6fam"]["halting_outcome_mismatches"] == 0
        assert summary["stage_d_calibration_6fam"]["halting_token_prefix_mismatches"] == 0
        assert summary["stage_d_calibration_6fam"]["proxy_gate_decision"] == "ok"
        se = summary["stage_e_disjoint_6fam"]
        assert se["eval_task_count"] == 18
        assert se["arm_e0_full_forked"]["status"] == "measured"
        assert se["arm_e2_atomic_cell_cpps_hc"]["status"] == "measured"
        assert se["arm_e2_atomic_cell_cpps_hc"]["halting_outcome_mismatches"] == 0
        assert se["arm_e2_atomic_cell_cpps_hc"]["exact_winner_match_vs_separate_reference"] is True
        assert se["arm_e2_atomic_cell_cpps_hc"]["full_audit_cells_purchased"] < 72
        assert se["disjoint_eval_200seed_audit_comparison"]["arms"]["atomic_cell_cpps_hc"]["wrong_winner_rate"] == 0.0
        assert se["arm_e1_prospective"]["status"] == "measured"
        assert se["arm_e1_prospective"]["eval_halting_outcome_mismatches"] == 0
        assert se["arm_e3_row_poll"]["status"] == "measured"
        # Verify Step-8 continuation replayed 8 steps on unhalted audited cells in Stage E1!
        e1_rows = [
            json.loads(ln)
            for ln in (out_pe / "stage_e_live_audit_cells.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        full_e1_rows = [r for r in e1_rows if r.get("phase") == "full_cell"]
        assert full_e1_rows and any(int(r.get("p1_continuation_replayed_steps", 0)) == 8 for r in full_e1_rows)

        # Verify SHA-256-verified Stage D calibration resume produces 100% identical Stage E outcomes!
        out_pe_res = tmp_path / "path_e_resumed_out"
        out_pe_res.mkdir()
        summary_res = _run_path_e_pilot(
            model_dir=tmp_path,
            appworld_root=tmp_path,
            sglang_url=srv.base_url,
            out_dir=out_pe_res,
            num_workers=8,
            step_timeout_s=30.0,
            task_timeout_s=60.0,
            regime="A_same_oracle_deterministic",
            image_tag="test",
            deadline_epoch=None,
            anchor_phase1b_dir=None,
            amendment_id=REQUIRED_PATH_E_AMENDMENT_ID,
            pool_backend="local_sqlite",
            use_mock_tokenizer=True,
            resume_cal_dir=out_pe,
        )
        assert summary_res["telemetry"]["total_calls"] < summary["telemetry"]["total_calls"]  # Stage D skipped!
        assert summary_res["provenance"]["config_sha256"] == summary["provenance"]["config_sha256"]
        assert summary_res["stage_d_calibration_6fam"]["resumed_from_dir"] == str(out_pe)
        se_res = summary_res["stage_e_disjoint_6fam"]
        assert se_res["arm_e0_full_forked"]["full_tgc_totals"] == se["arm_e0_full_forked"]["full_tgc_totals"]
        assert se_res["arm_e2_atomic_cell_cpps_hc"]["winner_index"] == se["arm_e2_atomic_cell_cpps_hc"]["winner_index"]
        assert se_res["arm_e1_prospective"]["winner_index"] == se["arm_e1_prospective"]["winner_index"]
        assert se_res["arm_e3_row_poll"]["winner_index"] == se["arm_e3_row_poll"]["winner_index"]


def test_s2_r39_path_e_resume_ceiling_upgrade_and_authorized_overage(tmp_path: pathlib.Path) -> None:
    import datetime as _dt
    from decimal import Decimal as _Dec
    import pathlib as _pl

    from gateaudit.spend_guard import (
        HARD_MAX_AUTHORIZED_OVERAGE_USD,
        HARD_MAX_CUMULATIVE_BUDGET_USD,
        HARD_MAX_PATH_E_RESUME_ALLOC_MIN,
        MIGRATED_PRIOR_AUTHORITY_CODE_SHA256,
        REQUIRED_PATH_E_AMENDMENT_ID,
        compute_authoritative_exposure_exact,
        compute_spend_guard_code_sha256,
        execute_spend_authority_op,
        parse_and_validate_modal_billing,
        parse_post_run_modal_billing_best_effort,
        write_volume_terminal_marker,
    )

    assert "a4c2ef77ee6d5b9c52e00711868fdfe1829c06efa4952502ccb24ec428aca219" in MIGRATED_PRIOR_AUTHORITY_CODE_SHA256
    to_s, _r, ex_q, ceil_q = compute_authoritative_exposure_exact("path_e_resume", "4.7124")
    assert HARD_MAX_PATH_E_RESUME_ALLOC_MIN == 108 and to_s == 6480
    assert ex_q == _Dec("8.48232") and ceil_q == _Dec("8.4824")

    class _DummyVol:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

    vol = _DummyVol()
    gr = tmp_path / "guard_r39"
    lp = gr / "account_ledger.json"
    auth_sha = compute_spend_guard_code_sha256(
        _pl.Path(__file__).resolve().parents[1] / "scripts" / "spend_authority.py"
    )
    execute_spend_authority_op(vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_sha, op="bootstrap")
    upg = execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_sha,
        op="upgrade_ceiling", expected_authority_code_sha256=auth_sha,
    )
    assert upg["ledger"]["cumulative_ceiling_usd"] == HARD_MAX_CUMULATIVE_BUDGET_USD
    rev_sha = upg["ledger_state_sha256"]

    raw_rates = {
        "gpu_hour_cost_h100": "3.95000",
        "cpu_hour_cost": "0.04730",
        "mem_gib_hour_cost": "0.00800",
    }
    raw_pre = {
        "metered_cost": "25.32255631",
        "billed_cost": "0E-8",
        "adjustments": {
            "reservation_adjustment": "-0E-8",
            "free_storage": "-0.14039083",
            "credits": "-25.17000000",
            "network_egress_allowance": "-0.01216548",
            "plan_cost": "0E-8",
        },
        "metered_cost_breakdown": {
            "volumes": "0.14039083",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216548",
            "ephemeral_apps": "25.12900194",
            "deployed_apps": "0.04099806",
        },
    }
    b_pre = parse_and_validate_modal_billing(
        raw_pre,
        raw_rates,
        platform_timeout_s=6480,
        summary_started_utc=_dt.datetime(2026, 11, 27, 16, 20, 0, tzinfo=_dt.timezone.utc),
        now_utc=_dt.datetime(2026, 11, 27, 16, 20, 2, tzinfo=_dt.timezone.utc),
        authorized_overage_usd=HARD_MAX_AUTHORIZED_OVERAGE_USD,
    )
    assert _Dec(b_pre["remaining_free_credit_exact"]) == _Dec("4.83")
    tok = "tok_path_e_resume_r39_secret_123456"
    t0 = _dt.datetime(2026, 11, 27, 16, 20, 5, tzinfo=_dt.timezone.utc)
    res = execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_sha, op="reserve",
        attempt_id="pe_resume_test", mode="path_e_resume", max_allocation_minutes=108,
        num_workers=8, regime="A_same_oracle_deterministic", amendment_id=REQUIRED_PATH_E_AMENDMENT_ID,
        remaining_free_credit_usd=b_pre["remaining_free_credit_exact"],
        caller_budget_cap_usd=HARD_MAX_CUMULATIVE_BUDGET_USD,
        observed_all_in_rate_usd_hr="4.7124", ticket_token=tok,
        expected_authority_code_sha256=auth_sha,
        billing_pre_queried_utc="2026-11-27T16:20:00Z", billing_pre_cycle_month="2026-11",
        billing_pre_ledger_state_sha256=rev_sha,
        billing_pre_raw_summary=raw_pre, billing_pre_rates=raw_rates, now_utc=t0,
    )
    assert res["projected_max_usd"] == 8.4824
    execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_sha, op="check_claim_admissible",
        attempt_id="pe_resume_test", mode="path_e_resume", max_allocation_minutes=108,
        ticket_token=tok, expected_authority_code_sha256=auth_sha, now_utc=t0 + _dt.timedelta(seconds=3),
    )
    execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_sha, op="claim",
        attempt_id="pe_resume_test", mode="path_e_resume", max_allocation_minutes=108,
        ticket_token=tok, expected_authority_code_sha256=auth_sha, modal_app_id="ap-resumetest99",
        now_utc=t0 + _dt.timedelta(seconds=6),
    )
    write_volume_terminal_marker(
        gr, "pe_resume_test",
        {
            "version": "gateaudit_terminal_marker_v2",
            "attempt_id": "pe_resume_test",
            "mode": "path_e_resume",
            "owner_claimed": True,
            "alloc_start_utc": "2026-11-27T16:20:11Z",
            "terminal_utc": "2026-11-27T17:40:11Z",
            "ok": True,
            "driver_rc": 0,
            "driver_timed_out": False,
            "final_summary_present": True,
            "fatal_error": None,
            "modal_app_id": "ap-resumetest99",
            "driver_pg_verified_dead": True,
            "sglang_pg_verified_dead": True,
            "teardown_error": None,
            "pre_commit_container_ns": 4800 * 10**9,
            "pre_commit_container_s": 4800.0,
        },
    )
    # Post-run: $6.2832 compute ($4.83 covered by credits -> $30.00, $1.4532 billed <= $6.00 overage cap!)
    raw_post = {
        "metered_cost": "31.60575631",
        "billed_cost": "1.45320000",
        "adjustments": {
            "reservation_adjustment": "-0E-8",
            "free_storage": "-0.14039083",
            "credits": "-30.00000000",
            "network_egress_allowance": "-0.01216548",
            "plan_cost": "0E-8",
        },
        "metered_cost_breakdown": {
            "volumes": "0.14039083",
            "llm_tokens": "0E-8",
            "network_egress": "0.01216548",
            "ephemeral_apps": "31.41220194",
            "deployed_apps": "0.04099806",
        },
    }
    b_post, err_p = parse_post_run_modal_billing_best_effort(
        summary_obj=raw_post, rates_obj=raw_rates,
        summary_started_utc="2026-11-27T18:05:00Z", summary_queried_utc="2026-11-27T18:05:01Z",
    )
    assert err_p is None and b_post is not None
    rows_post = [
        {"object_id": "ap-resumetest99", "interval_start": "2026-11-27T16:00:00", "resource": "H100", "cost": "2.63333334"},
        {"object_id": "ap-resumetest99", "interval_start": "2026-11-27T16:00:00", "resource": "CPU", "cost": "0.25226667"},
        {"object_id": "ap-resumetest99", "interval_start": "2026-11-27T16:00:00", "resource": "Memory", "cost": "0.25600000"},
        {"object_id": "ap-resumetest99", "interval_start": "2026-11-27T17:00:00", "resource": "H100", "cost": "2.63333332"},
        {"object_id": "ap-resumetest99", "interval_start": "2026-11-27T17:00:00", "resource": "CPU", "cost": "0.25226667"},
        {"object_id": "ap-resumetest99", "interval_start": "2026-11-27T17:00:00", "resource": "Memory", "cost": "0.25600000"},
    ]
    rec_ok = execute_spend_authority_op(
        vol=vol, guard_root=gr, account_ledger=lp, authority_sha=auth_sha, op="reconcile",
        attempt_id="pe_resume_test", requested_status="completed_ok", observed_cost_usd="6.2846",
        expected_authority_code_sha256=auth_sha,
        billing_status="verified_zero_billed_attributed_credit_only",
        billing_evidence={
            "attempt_id": "pe_resume_test",
            "app_id": "ap-resumetest99",
            "billing_pre": b_pre,
            "billing_post": b_post,
            "billing_report_rows": rows_post,
            "run_started_utc": "2026-11-27T16:20:08Z",
            "run_finished_utc": "2026-11-27T17:40:11Z",
            "resource_window_started_utc": "2026-11-27T16:20:11Z",
            "resource_window_finished_utc": "2026-11-27T17:40:11Z",
            "container_min_cost_usd": "6.2832",
            "post_commit_container_ns": 4800 * 10**9,
        },
        now_utc=_dt.datetime(2026, 11, 27, 18, 5, 5, tzinfo=_dt.timezone.utc),
    )["reconciliation"]
    assert rec_ok["status"] == "completed_ok"
    assert rec_ok["billing_status"] == "verified_zero_billed_attributed_credit_only"
    assert rec_ok["billing_authority_verified"] is True












