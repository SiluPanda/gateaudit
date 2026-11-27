#!/usr/bin/env python3
"""
GateAudit Step-2 Modal `1x H100 80GB HBM3` Pilot Launcher (Hardened per S2-R1 through S2-R5).

Cost, Safety & Provenance Guarantees:
  - Delegates ALL reservations AND ALL reconciliations to the SINGLE DEPLOYED Modal Spend Authority
    (`modal deploy scripts/spend_authority.py` -> `gateaudit-spend-authority / handle_spend_op`,
    `max_containers=1`, default concurrency=1), serializing EVERY checkout, machine, and ephemeral
    `modal run` invocation globally BEFORE any H100 GPU is ever allocated!
  - The deployed authority derives `platform_timeout_s` and `projected_max_usd` authoritatively from
    `mode` and `max(AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR, observed_rate)` (`114 min` = `6840s` ->
    `$8.9536 <= $9.00`; `preflight` = `600s` -> `$0.7854`; cumulative Path D ceiling `$11.50`), and
    enforces owner-evidence release (requiring `/cache/spend_guard/terminal/<attempt_id>.json` proving
    `owner_claimed=True`, `driver_pg_verified_dead=True`, `sglang_pg_verified_dead=True`, `teardown_error=None`).
  - Separates `driver_pg_verified_dead` (catching `ProcessGroupTeardownError` from `WallClockWatchdog`)
    and `sglang_pg_verified_dead`; either uncertain or non-owner retains a blocking `unverified_stop`.
  - Complete pre-SGLang cryptographic verification: H100 HBM3/SXM5 (rejecting PCIe), exact pinned
    runtime versions, ALL 9 frozen Qwen3-8B file SHA-256s (including all 5 `.safetensors` weight shards),
    exact chat `template_sha256`, ALL frozen protocol/parser/roster/prompt/historical-Phase-1b hashes,
    TRUE DEFAULT-DENY `extract_dev_only_appworld_tar` (`PurePosixPath.parts` + `O_CREAT|O_EXCL`),
    AND exact 19-family ranked manifest SHA-256!
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import re
import secrets
import subprocess
import sys
import time
import urllib.request
import modal

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), "/workspace"):
    if _p not in sys.path and pathlib.Path(_p).exists():
        sys.path.insert(0, _p)

from gateaudit.spend_guard import (
    BILLABLE_MODES,
    HARD_MAX_AUTHORIZED_OVERAGE_USD,
    HARD_MAX_CUMULATIVE_BUDGET_USD,
    HARD_MAX_PATH_D_ALLOC_MIN,
    HARD_MAX_PATH_D_BUDGET_USD,
    HARD_MAX_PATH_E_ALLOC_MIN,
    HARD_MAX_PATH_E_RESUME_ALLOC_MIN,
    HARD_MAX_PREFLIGHT_ALLOC_MIN,
    HARD_MAX_SINGLE_RUN_USD,
    REQUIRED_PATH_D_AMENDMENT_ID,
    REQUIRED_PATH_D_REGIME,
    REQUIRED_PATH_D_WORKERS,
    REQUIRED_PATH_E_AMENDMENT_ID,
    REQUIRED_PATH_E_REGIME,
    REQUIRED_PATH_E_WORKERS,
    TERMINAL_MARKER_VERSION,
    _atomic_write_json,
    _ceil_usd4,
    _to_exact_decimal,
    _utc_now_iso,
    apply_post_run_billing_compliance,
    assert_post_run_cli_success,
    compute_authoritative_exposure_exact,
    compute_authoritative_exposure_usd,
    compute_duration_cost_exact,
    compute_exact_duration_seconds_fraction,
    compute_ledger_state_sha256,
    compute_spend_guard_code_sha256,
    loads_json_exact,
    parse_and_validate_modal_billing,
    platform_timeout_seconds_for_mode,
    query_post_run_modal_billing_report,
    query_post_run_modal_billing_summary_and_rates,
    query_pre_run_modal_billing_summary_and_rates,
    validate_launch_limits,
    write_volume_terminal_marker,
)

APP_NAME = "gateaudit-h100-pilot"
AUTHORITY_APP_NAME = "gateaudit-spend-authority"
AUTHORITY_FN_NAME = "handle_spend_op"
VOLUME_NAME = "gateaudit-cache"
SGLANG_IMAGE_TAG = "lmsysorg/sglang:v0.5.10.post1-cu130-runtime"
CONTAINER_CPU = 8.0
CONTAINER_MEM_MIB = 49152  # 48 GiB
FREE_TRIAL_CREDIT_USD = 30.00
TEARDOWN_RESERVE_S = 180.0
PINNED_MODEL_MARKER = "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
PINNED_SGLANG_VERSION = "0.5.10.post1"
PINNED_TORCH_VERSION = "2.9.1+cu130"
PINNED_CUDA_VERSION = "13.0"
PINNED_APPWORLD_VERSION = "0.1.3.post1"
PINNED_TRANSFORMERS_VERSION = "4.51.3"

PATH_D_PLATFORM_TIMEOUT_S = platform_timeout_seconds_for_mode("path_d_pilot")  # 6840s (114 min)
PATH_E_PLATFORM_TIMEOUT_S = platform_timeout_seconds_for_mode("path_e_pilot")  # 4920s (82 min)
PATH_E_RESUME_PLATFORM_TIMEOUT_S = platform_timeout_seconds_for_mode("path_e_resume")  # 6480s (108 min)
PREFLIGHT_PLATFORM_TIMEOUT_S = platform_timeout_seconds_for_mode("preflight")  # 600s (10 min)

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

h100_image = (
    modal.Image.from_registry(SGLANG_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/*",
        "python3 -m venv /opt/appworld-venv",
        "/opt/appworld-venv/bin/pip install --upgrade pip",
        "/opt/appworld-venv/bin/pip install appworld==0.1.3.post1 transformers==4.51.3 'jinja2>=3.1.0' 'httpx>=0.27.0,<0.28.0'",
        "/opt/appworld-venv/bin/appworld install",
    )
    .env({
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SGLANG_DISABLE_CUDNN_CHECK": "1",
    })
    .add_local_dir(str(REPO_ROOT / "gateaudit"), remote_path="/workspace/gateaudit")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
)


def _get_deployed_spend_authority() -> modal.Function:
    """Lookup the SINGLE deployed account-wide spend authority (`modal deploy scripts/spend_authority.py`)."""
    return modal.Function.from_name(AUTHORITY_APP_NAME, AUTHORITY_FN_NAME)


def _verify_deployed_authority_revision(
    authority_fn: modal.Function,
    authority_script_path: pathlib.Path,
    *,
    existing_response: dict | None = None,
) -> tuple[str, dict]:
    """Verify the live deployed spend authority runs the exact expected `spend_guard.py` + `spend_authority.py` SHA-256."""
    expected_sha = compute_spend_guard_code_sha256(authority_script_path)
    resp = existing_response if existing_response is not None else authority_fn.remote("status", attempt_id="")
    got_sha = resp.get("authority_code_sha256") if isinstance(resp, dict) else None
    if got_sha != expected_sha:
        raise RuntimeError(
            f"DEPLOYED SPEND AUTHORITY REVISION MISMATCH: deployed authority_code_sha256={got_sha!r} "
            f"!= expected {expected_sha!r}. Redeploy via `modal deploy scripts/spend_authority.py` before launching!"
        )
    return expected_sha, dict(resp)


def _file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _local_git_provenance() -> dict:
    head = "unknown"
    dirty: list[dict] = []
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, timeout=10).strip()
        st = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True, timeout=10)
        for ln in st.splitlines():
            if not ln.strip():
                continue
            rel = ln[3:].strip().split(" -> ")[-1]
            p = REPO_ROOT / rel
            if p.is_file():
                dirty.append({"path": rel, "sha256_16": _file_sha256(p)[:16]})
    except Exception:
        pass
    return {"git_head": head, "dirty_files": dirty}


def _query_verified_modal_billing(
    *,
    platform_timeout_s: int = PATH_D_PLATFORM_TIMEOUT_S,
    enforce_free_credit_policy: bool = True,
    authorized_overage_usd: float = 0.0,
) -> dict:
    """Query authoritative live Modal CLI billing summary & rates JSON (strict pre-launch path, exact lexemes)."""
    return query_pre_run_modal_billing_summary_and_rates(
        platform_timeout_s=platform_timeout_s,
        container_cpu=CONTAINER_CPU,
        container_mem_mib=CONTAINER_MEM_MIB,
        credit_grant_usd=FREE_TRIAL_CREDIT_USD,
        enforce_free_credit_policy=enforce_free_credit_policy,
        authorized_overage_usd=authorized_overage_usd,
    )


def _query_post_run_modal_billing_summary_and_rates() -> tuple[dict | None, str | None]:
    """Post-run non-discarding billing query delegating to shared spend_guard query boundary."""
    return query_post_run_modal_billing_summary_and_rates(
        container_cpu=CONTAINER_CPU,
        container_mem_mib=CONTAINER_MEM_MIB,
        credit_grant_usd=FREE_TRIAL_CREDIT_USD,
    )


def _query_modal_billing_report(start_date_utc: str) -> tuple[list[dict] | None, str | None]:
    """Query Modal hourly resource billing report preserving exact numeric lexemes & adverse recovery on duplicate keys."""
    return query_post_run_modal_billing_report(start_date_utc)


def _verify_h100_hardware() -> dict:
    """Enforce exact 1x NVIDIA H100 80GB HBM3/SXM5 hardware (rejecting PCIe) AND exact pinned runtimes."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        text=True,
        timeout=30,
    )
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"Preregistered hardware target is EXACTLY 1 GPU, detected {len(lines)}: {lines}")
    parts = [p.strip() for p in lines[0].split(",")]
    name, mem_str, drv = parts[0], parts[1], parts[2]
    mem_mib = int(mem_str)
    regex_match = bool(re.fullmatch(r"\ANVIDIA H100(?: 80GB HBM3| SXM5 80GB)\Z", name))
    if not regex_match or not (75000 <= mem_mib <= 86000):
        raise RuntimeError(
            f"Expected 1x NVIDIA H100 80GB HBM3/SXM5 (75000..86000 MiB), detected {name!r} ({mem_mib} MiB, driver={drv})."
        )
    sgl_raw = subprocess.check_output(
        [sys.executable, "-c", "import json, sglang, torch; print(json.dumps([sglang.__version__, torch.__version__, torch.version.cuda]))"],
        text=True,
        timeout=30,
    ).strip()
    sgl_lines = [ln.strip() for ln in sgl_raw.splitlines() if ln.strip()]
    if not sgl_lines:
        raise RuntimeError("Empty stdout when querying sglang/torch versions.")
    sgl_v, torch_v, cuda_v = json.loads(sgl_lines[-1])
    aw_raw = subprocess.check_output(
        ["/opt/appworld-venv/bin/python", "-c", "import json, appworld, transformers; print(json.dumps([appworld.__version__, transformers.__version__]))"],
        text=True,
        timeout=30,
    ).strip()
    aw_lines = [ln.strip() for ln in aw_raw.splitlines() if ln.strip()]
    if not aw_lines:
        raise RuntimeError("Empty stdout when querying appworld/transformers versions.")
    aw_v, tf_v = json.loads(aw_lines[-1])
    if sgl_v != PINNED_SGLANG_VERSION or torch_v != PINNED_TORCH_VERSION or cuda_v != PINNED_CUDA_VERSION:
        raise RuntimeError(
            f"Pinned base runtime mismatch: got sglang={sgl_v!r}, torch={torch_v!r}, cuda={cuda_v!r}; "
            f"expected {PINNED_SGLANG_VERSION!r}, {PINNED_TORCH_VERSION!r}, {PINNED_CUDA_VERSION!r}."
        )
    if aw_v != PINNED_APPWORLD_VERSION or tf_v != PINNED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"Pinned venv runtime mismatch: got appworld={aw_v!r}, transformers={tf_v!r}; "
            f"expected {PINNED_APPWORLD_VERSION!r}, {PINNED_TRANSFORMERS_VERSION!r}."
        )
    info = {
        "gpu_name": name,
        "gpu_mem_mib": mem_mib,
        "driver_version": drv,
        "launch_script_regex_match": regex_match,
        "sglang_version": sgl_v,
        "torch_version": torch_v,
        "cuda_version": cuda_v,
        "appworld_version": aw_v,
        "transformers_version": tf_v,
        "image_tag": SGLANG_IMAGE_TAG,
        "container_cpu": CONTAINER_CPU,
        "container_mem_mib": CONTAINER_MEM_MIB,
    }
    print("[h100] Hardware & pinned runtimes verified:", json.dumps(info), flush=True)
    return info


def _verify_pinned_model_dir(model_dir: pathlib.Path) -> dict:
    """
    Cryptographically verify pinned Qwen3-8B model revision BEFORE SGLang boot:
      - `.gateaudit_pinned_ok` exact revision string
      - Exact SHA-256 of config.json, tokenizer_config.json, tokenizer.json, model.safetensors.index.json,
        AND ALL 5 safetensors weight shards against `FROZEN_QWEN3_MODEL_FILE_SHA256`!
      - Exact `HuggingFaceChatTokenizerAdapter.template_sha256` against `FROZEN_PATH_D_MANIFEST["template_sha256"]`!
    """
    from scripts.h100_driver import FROZEN_PATH_D_MANIFEST, FROZEN_QWEN3_MODEL_FILE_SHA256

    marker = model_dir / ".gateaudit_pinned_ok"
    if not marker.is_file():
        raise RuntimeError(f"Pre-staged pinned model marker missing at {marker}.")
    marker_txt = marker.read_text(encoding="utf-8").strip()
    if marker_txt != PINNED_MODEL_MARKER:
        raise RuntimeError(f"Pinned model marker mismatch: got {marker_txt!r}, expected {PINNED_MODEL_MARKER!r}.")

    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise RuntimeError(f"Pinned model directory missing {idx_path}.")
    idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
    shard_names = sorted(set(idx_obj.get("weight_map", {}).values()))
    expected_shards = sorted(k for k in FROZEN_QWEN3_MODEL_FILE_SHA256 if k.endswith(".safetensors"))
    if shard_names != expected_shards:
        raise RuntimeError(f"Pinned model shard manifest mismatch: got {shard_names}, expected {expected_shards}.")

    verified_hashes: dict[str, str] = {}
    t_hash = time.monotonic()
    for fname, exp_sha in FROZEN_QWEN3_MODEL_FILE_SHA256.items():
        fp = model_dir / fname
        if not fp.is_file():
            raise RuntimeError(f"Pinned model directory missing required file: {fp}")
        got_sha = _file_sha256(fp)
        if got_sha != exp_sha:
            raise RuntimeError(
                f"PINNED MODEL CRYPTOGRAPHIC MISMATCH on {fname}: got {got_sha}, expected {exp_sha}."
            )
        verified_hashes[fname] = got_sha

    tpl_cmd = (
        "import sys; sys.path.insert(0, '/workspace'); "
        "from transformers import AutoTokenizer; "
        "from gateaudit.harnesses import HuggingFaceChatTokenizerAdapter, PINNED_QWEN3_REVISION; "
        f"hf = AutoTokenizer.from_pretrained({str(model_dir)!r}, local_files_only=True); "
        "ad = HuggingFaceChatTokenizerAdapter(hf, 'Qwen/Qwen3-8B', PINNED_QWEN3_REVISION); "
        "print(ad.template_sha256)"
    )
    tpl_raw = subprocess.check_output(["/opt/appworld-venv/bin/python", "-c", tpl_cmd], text=True, timeout=60).strip()
    tpl_lines = [ln.strip() for ln in tpl_raw.splitlines() if ln.strip()]
    if not tpl_lines:
        raise RuntimeError("Failed to compute tokenizer chat template SHA-256.")
    got_tpl_sha = tpl_lines[-1]
    if got_tpl_sha != FROZEN_PATH_D_MANIFEST["template_sha256"]:
        raise RuntimeError(
            f"PINNED CHAT TEMPLATE SHA-256 MISMATCH: got {got_tpl_sha}, "
            f"expected {FROZEN_PATH_D_MANIFEST['template_sha256']}."
        )

    return {
        "marker": marker_txt,
        "shard_count": len(shard_names),
        "all_weights_and_metadata_sha256_verified": True,
        "template_sha256": got_tpl_sha,
        "verify_s": round(time.monotonic() - t_hash, 2),
        "file_sha256": verified_hashes,
    }


def _wait_for_sglang_health(port: int, sgl_proc: subprocess.Popen, log_path: pathlib.Path, deadline_mono: float) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    max_boot_deadline = min(deadline_mono, t0 + 240.0)
    while time.monotonic() < max_boot_deadline:
        if sgl_proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"SGLang server exited prematurely (rc={sgl_proc.returncode}). Log tail:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if 200 <= resp.status < 300:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(1.5)
    tail = log_path.read_text(encoding="utf-8", errors="ignore")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"SGLang server did not become healthy before deadline. Log tail:\n{tail}")


def _resolve_container_modal_app_id() -> str | None:
    """Resolve the running Modal container's own `ap-...` app ID (fixes S2-R21 P0-2)."""
    candidates: list[object] = [getattr(app, "app_id", None)]
    try:
        c_app = modal.App._get_container_app() if hasattr(modal.App, "_get_container_app") else None
        candidates.append(getattr(c_app, "app_id", None))
    except Exception:
        pass
    candidates.append(os.environ.get("MODAL_APP_ID"))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _finalize_subprocess_teardown(
    *,
    ticket_claimed: bool,
    driver_spawn_state: str,
    driver_watchdog: Any,
    driver_pg_verified_dead: bool,
    sgl_spawn_state: str,
    sgl_proc: subprocess.Popen | None,
    sgl_pgid: int | None,
    sglang_pg_verified_dead: bool,
    teardown_error: str | None,
    kill_pg_fn: Any,
) -> tuple[bool, bool, str | None]:
    """
    Fault-isolated subprocess teardown state resolution shared by `_run_h100_job`'s `finally:`
    (fixes S2-R33 P0-2 & S2-R34 P0-2): explicitly distinguishes `not_attempted`,
    `start_outcome_unknown`, and `handle_published` for BOTH driver and SGLang subprocesses,
    ALWAYS attempting verified process-group teardown whenever a handle is already available
    (even if interrupted between `Popen` return and state-string update!) using captured PGID
    or new-session `proc.pid`, and retaining `*_pg_verified_dead=False` whenever no handle
    exists for an attempted start or exit cannot be verified!
    """
    eff_driver_spawn_state = (
        driver_watchdog.spawn_state
        if (driver_watchdog is not None and getattr(driver_watchdog, "spawn_state", "not_attempted") != "not_attempted")
        else driver_spawn_state
    )
    drv_proc = getattr(driver_watchdog, "last_proc", None) if driver_watchdog is not None else None
    drv_pgid = getattr(driver_watchdog, "last_pgid", None) if driver_watchdog is not None else None
    if drv_proc is not None:
        if not driver_pg_verified_dead:
            eff_drv_pgid = drv_pgid if drv_pgid is not None else getattr(drv_proc, "pid", None)
            try:
                driver_pg_verified_dead = bool(
                    kill_pg_fn(
                        drv_proc,
                        pgid=eff_drv_pgid,
                        grace_seconds=5.0,
                        verify_timeout_s=5.0,
                    )
                )
                if not driver_pg_verified_dead:
                    teardown_error = (teardown_error + "; " if teardown_error else "") + (
                        "kill_driver_pg: process-group exit not verified"
                    )
            except BaseException as dtexc:
                driver_pg_verified_dead = False
                teardown_error = (teardown_error + "; " if teardown_error else "") + (
                    f"kill_driver_pg: {type(dtexc).__name__}: {dtexc}"
                )
    elif eff_driver_spawn_state != "not_attempted":
        driver_pg_verified_dead = False
        teardown_error = (teardown_error + "; " if teardown_error else "") + (
            "driver_pg: subprocess Popen attempted with outcome unknown (no handle published); "
            "cannot verify process-group exit"
        )
    elif ticket_claimed:
        driver_pg_verified_dead = True

    if sgl_proc is not None:
        if not sglang_pg_verified_dead:
            eff_sgl_pgid = sgl_pgid if sgl_pgid is not None else getattr(sgl_proc, "pid", None)
            try:
                sglang_pg_verified_dead = bool(
                    kill_pg_fn(sgl_proc, pgid=eff_sgl_pgid, grace_seconds=5.0, verify_timeout_s=5.0)
                )
                if not sglang_pg_verified_dead:
                    teardown_error = (teardown_error + "; " if teardown_error else "") + (
                        "kill_sglang_pg: process-group exit not verified"
                    )
            except BaseException as texc:
                sglang_pg_verified_dead = False
                teardown_error = (teardown_error + "; " if teardown_error else "") + (
                    f"kill_sglang_pg: {type(texc).__name__}: {texc}"
                )
    elif sgl_spawn_state != "not_attempted":
        sglang_pg_verified_dead = False
        teardown_error = (teardown_error + "; " if teardown_error else "") + (
            "sglang_pg: subprocess Popen attempted with outcome unknown (no handle published); "
            "cannot verify process-group exit"
        )
    elif ticket_claimed:
        sglang_pg_verified_dead = True

    return driver_pg_verified_dead, sglang_pg_verified_dead, teardown_error


def _run_h100_job(
    *,
    mode: str,
    attempt_id: str,
    ticket_token: str,
    regime: str,
    max_allocation_minutes: int,
    num_workers: int,
    step_timeout_s: float,
    task_timeout_s: float,
    full_max_gen_tokens: int = 4096,
    amendment_id: str = "",
    anchor_phase1b_rel: str = "phase1b_dev_v3",
    resume_cal_rel: str = "",
    invocation_meta: dict | None = None,
) -> dict:
    # ALLOCATION-LEVEL MONOTONIC TIMER STARTS ON LINE 1 — ENTIRE BODY INSIDE TRY/FINALLY!
    t_alloc_start_ns = time.monotonic_ns()
    t_alloc_start = time.monotonic()
    alloc_start_utc = _utc_now_iso()
    container_modal_app_id = _resolve_container_modal_app_id()
    alloc_limit_s = float(max_allocation_minutes) * 60.0
    driver_deadline_mono = t_alloc_start + max(0.0, alloc_limit_s - TEARDOWN_RESERVE_S)
    driver_deadline_epoch = time.time() + max(0.0, driver_deadline_mono - time.monotonic())

    guard_root = pathlib.Path("/cache/spend_guard")
    out_dir = pathlib.Path("/cache/results") / attempt_id
    sgl_log = pathlib.Path(f"/tmp/sglang_{attempt_id}.log")

    hw_info: dict = {}
    model_attestation: dict = {}
    tar_extract_info: dict = {}
    pre_boot_manifest_hashes: dict = {}
    ticket_info: dict = {}
    unpack_s = 0.0
    sgl_boot_s = 0.0
    driver_rc = -1
    driver_timed_out = False
    driver_elapsed_s = 0.0
    driver_start_utc = ""
    watchdog_cap_s = 0.0
    sgl_cmd: list[str] = []
    driver_cmd: list[str] = []
    fatal_error: str | None = None
    teardown_error: str | None = None
    sgl_proc: subprocess.Popen | None = None
    sgl_pgid: int | None = None
    sgl_fh = None
    sgl_spawn_state = "not_attempted"  # "not_attempted" | "start_outcome_unknown" | "handle_published"
    driver_spawn_state = "not_attempted"  # "not_attempted" | "start_outcome_unknown" | "handle_published"
    driver_pg_verified_dead = False  # Fail-closed until verified!
    sglang_pg_verified_dead = False  # Fail-closed until verified!
    driver_watchdog: Any = None
    ticket_claimed = False
    out_dir_created = False
    expected_summary_name = (
        "path_d_summary.json"
        if mode == "path_d_pilot"
        else ("path_e_summary.json" if mode in ("path_e_pilot", "path_e_resume") else "preflight_report.json")
    )
    final_summary_present = False
    summary_artifact_error: str | None = None
    summary_obj: dict | None = None
    authority_code_sha256: str = ""

    sys.path.insert(0, "/workspace")
    from gateaudit.live_sglang import (
        ProcessGroupTeardownError,
        WallClockWatchdog,
        kill_process_group_verified,
        prepare_verified_dev_appworld_dir,
    )
    from scripts.h100_driver import FROZEN_PATH_D_MANIFEST, verify_path_d_cpu_manifest

    try:
        # 1. Mutually exclusive `reserved -> claimed` transition serialized inside the deployed authority,
        #    verifying exact deployed authority code revision SHA-256 matches launcher reservation!
        authority_fn_remote = _get_deployed_spend_authority()
        expected_remote_auth_sha = compute_spend_guard_code_sha256(pathlib.Path("/workspace/scripts/spend_authority.py"))
        if invocation_meta and invocation_meta.get("authority_code_sha256"):
            if invocation_meta["authority_code_sha256"] != expected_remote_auth_sha:
                raise RuntimeError(
                    f"ADMISSION REFUSED: GPU-side authority_code_sha256={expected_remote_auth_sha!r} "
                    f"!= launcher-reserved authority_code_sha256={invocation_meta['authority_code_sha256']!r}."
                )
        claim_resp = authority_fn_remote.remote(
            "claim",
            attempt_id=attempt_id,
            mode=mode,
            max_allocation_minutes=max_allocation_minutes,
            ticket_token=ticket_token,
            expected_authority_code_sha256=expected_remote_auth_sha,
            modal_app_id=container_modal_app_id,
        )
        authority_code_sha256, _ = _verify_deployed_authority_revision(
            authority_fn_remote,
            pathlib.Path("/workspace/scripts/spend_authority.py"),
            existing_response=claim_resp,
        )
        ticket_info = dict(claim_resp["ticket"])
        ticket_claimed = True
        cache_vol.reload()
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=False, exist_ok=False)
        out_dir_created = True
        cache_vol.commit()

        if (driver_deadline_mono - time.monotonic()) < 60.0:
            raise RuntimeError(
                f"Allocation cap {max_allocation_minutes}m leaves <60s after {TEARDOWN_RESERVE_S:.0f}s teardown reserve."
            )

        # 2. Complete pre-SGLang verification: H100 HBM3/SXM5, pinned runtimes, ALL 9 model/shard SHA-256s,
        #    chat template SHA-256, frozen Path D manifest & historical anchor SHA-256s!
        hw_info = _verify_h100_hardware()
        model_dir = pathlib.Path("/cache/hf/qwen3-8b-b968826")
        model_attestation = _verify_pinned_model_dir(model_dir)
        aw_tar = pathlib.Path("/cache/appworld_data.tar")
        if not aw_tar.is_file():
            raise RuntimeError(f"Pre-staged AppWorld archive missing at {aw_tar}; run scripts/modal_prestage.py first.")

        anchor_dir = pathlib.Path("/cache/results") / anchor_phase1b_rel.strip() if anchor_phase1b_rel.strip() else None
        resume_cal_dir = pathlib.Path("/cache/results") / resume_cal_rel.strip() if resume_cal_rel.strip() else None
        if mode in ("path_d_pilot", "path_e_pilot", "path_e_resume"):
            if anchor_dir is None or not anchor_dir.is_dir():
                raise RuntimeError(f"Mandatory historical anchor directory missing on Volume: {anchor_dir}")
            if resume_cal_dir is not None and not resume_cal_dir.is_dir():
                raise RuntimeError(f"Requested resume_cal_dir missing on Volume: {resume_cal_dir}")
            if mode == "path_d_pilot":
                pre_boot_manifest_hashes = verify_path_d_cpu_manifest(
                    amendment_id=amendment_id,
                    regime=regime,
                    num_workers=num_workers,
                    anchor_phase1b_dir=anchor_dir,
                )
            else:
                from scripts.h100_driver import verify_path_e_cpu_manifest

                pre_boot_manifest_hashes = verify_path_e_cpu_manifest(
                    amendment_id=amendment_id,
                    regime=regime,
                    num_workers=num_workers,
                    anchor_phase1b_dir=anchor_dir,
                )

        # 3. TRUE DEFAULT-DENY dev-only extraction of appworld_data.tar verifying pinned task-IDs,
        #    full extracted fixture-byte content SHA-256, AND 19-family ranked manifest BEFORE booting SGLang!
        local_aw = pathlib.Path("/tmp/appworld_local")
        t_unpack = time.monotonic()
        tar_extract_info, ranked_sha_disk = prepare_verified_dev_appworld_dir(
            aw_tar,
            local_aw,
            expected_dev_task_ids_sha256=FROZEN_PATH_D_MANIFEST["dev_task_ids_sha256"],
            expected_extracted_content_sha256=FROZEN_PATH_D_MANIFEST["dev_extracted_content_sha256"],
            expected_ranked_families_sha256=FROZEN_PATH_D_MANIFEST["dev_ranked_families_sha256"],
        )
        pre_boot_manifest_hashes["dev_task_ids_sha256"] = tar_extract_info["dev_task_ids_sha256"]
        pre_boot_manifest_hashes["dev_extracted_content_sha256"] = tar_extract_info["extracted_content_sha256"]
        pre_boot_manifest_hashes["dev_ranked_families_sha256"] = ranked_sha_disk
        pre_boot_manifest_hashes["template_sha256"] = model_attestation["template_sha256"]
        unpack_s = time.monotonic() - t_unpack
        print(
            f"[h100] Pre-SGLang manifest + model shards + default-deny dev extraction VERIFIED in {unpack_s:.2f}s "
            f"(files={tar_extract_info['extracted_files']}, denied={tar_extract_info['skipped_non_dev_members']})",
            flush=True,
        )

        # 4. Launch SGLang and immediately retain process-group ID!
        port = 30000
        sgl_cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            str(model_dir),
            "--dtype",
            "bfloat16",
            "--context-length",
            "32768",
            "--mem-fraction-static",
            "0.82",
            "--attention-backend",
            "fa3",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if regime == "A_same_oracle_deterministic":
            sgl_cmd.append("--enable-deterministic-inference")
        else:
            raise ValueError(f"Unsupported or unauthorized regime {regime!r}")

        print("[h100] Launching SGLang:", " ".join(sgl_cmd), flush=True)
        sgl_fh = sgl_log.open("w", encoding="utf-8")
        sgl_spawn_state = "start_outcome_unknown"
        sgl_proc = subprocess.Popen(
            sgl_cmd,
            stdout=sgl_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        sgl_spawn_state = "handle_published"
        sgl_pgid = int(sgl_proc.pid)
        try:
            sgl_pgid = os.getpgid(sgl_proc.pid)
        except ProcessLookupError:
            sgl_pgid = int(sgl_proc.pid)

        sgl_boot_s = _wait_for_sglang_health(port, sgl_proc, sgl_log, deadline_mono=driver_deadline_mono)
        print(f"[h100] SGLang server healthy in {sgl_boot_s:.1f}s on port {port} (pgid={sgl_pgid})", flush=True)

        remaining_for_driver_s = driver_deadline_mono - time.monotonic()
        if remaining_for_driver_s < 45.0:
            raise RuntimeError(
                f"Allocation cap exceeded before driver start: remaining={remaining_for_driver_s:.1f}s."
            )

        driver_cmd = [
            "/opt/appworld-venv/bin/python",
            "/workspace/scripts/h100_driver.py",
            "--mode",
            mode,
            "--model-dir",
            str(model_dir),
            "--appworld-root",
            str(local_aw),
            "--sglang-url",
            f"http://127.0.0.1:{port}",
            "--out-dir",
            str(out_dir),
            "--num-workers",
            str(num_workers),
            "--step-timeout-s",
            str(step_timeout_s),
            "--task-timeout-s",
            str(task_timeout_s),
            "--full-max-gen-tokens",
            str(full_max_gen_tokens),
            "--regime",
            regime,
            "--image-tag",
            SGLANG_IMAGE_TAG,
            "--deadline-epoch",
            f"{driver_deadline_epoch:.3f}",
        ]
        if amendment_id.strip():
            driver_cmd.extend(["--amendment-id", amendment_id.strip()])
        if anchor_dir is not None:
            driver_cmd.extend(["--anchor-phase1b-dir", str(anchor_dir)])
        if resume_cal_dir is not None:
            driver_cmd.extend(["--resume-cal-dir", str(resume_cal_dir)])
        driver_cmd.extend(["--dev-content-sha256", str(tar_extract_info["extracted_content_sha256"])])

        watchdog_cap_s = remaining_for_driver_s
        driver_start_utc = _utc_now_iso()
        print(
            f"[h100] Starting driver under allocation-level WallClockWatchdog "
            f"(driver cap={watchdog_cap_s:.0f}s, total alloc cap={max_allocation_minutes}m)...",
            flush=True,
        )
        driver_watchdog = WallClockWatchdog(max_wall_seconds=watchdog_cap_s, grace_seconds=10.0)
        driver_spawn_state = "start_outcome_unknown"
        try:
            driver_rc, driver_timed_out, driver_elapsed_s = driver_watchdog.run_command(
                driver_cmd, cwd=pathlib.Path("/workspace")
            )
            driver_spawn_state = driver_watchdog.spawn_state
            driver_pg_verified_dead = bool(driver_watchdog.last_group_verified_dead)
        except ProcessGroupTeardownError as pge:
            driver_spawn_state = driver_watchdog.spawn_state
            driver_pg_verified_dead = False
            teardown_error = (teardown_error + "; " if teardown_error else "") + f"driver_pg: {pge}"
            raise
        print(
            f"[h100] Driver finished: rc={driver_rc}, timed_out={driver_timed_out}, elapsed={driver_elapsed_s:.1f}s",
            flush=True,
        )
    except BaseException as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
    finally:
        # Fault-isolated teardown: explicitly distinguish `not_attempted`, `start_outcome_unknown`,
        # and `handle_published` for BOTH driver and SGLang subprocesses (fixes S2-R33 P0-2)!
        # An attempted `Popen` that raised without returning a handle is NEVER certified dead!
        t_tear = time.monotonic()
        driver_pg_verified_dead, sglang_pg_verified_dead, teardown_error = _finalize_subprocess_teardown(
            ticket_claimed=ticket_claimed,
            driver_spawn_state=driver_spawn_state,
            driver_watchdog=driver_watchdog,
            driver_pg_verified_dead=driver_pg_verified_dead,
            sgl_spawn_state=sgl_spawn_state,
            sgl_proc=sgl_proc,
            sgl_pgid=sgl_pgid,
            sglang_pg_verified_dead=sglang_pg_verified_dead,
            teardown_error=teardown_error,
            kill_pg_fn=kill_process_group_verified,
        )

        if sgl_fh is not None:
            try:
                sgl_fh.close()
            except Exception:
                pass
        if ticket_claimed and out_dir_created and sgl_log.exists():
            try:
                (out_dir / "sglang_server_tail.log").write_text(
                    sgl_log.read_text(encoding="utf-8", errors="ignore")[-20000:],
                    encoding="utf-8",
                )
            except Exception as lexc:
                teardown_error = (teardown_error + "; " if teardown_error else "") + f"copy_log: {lexc}"
        if ticket_claimed and out_dir_created:
            sum_path = out_dir / expected_summary_name
            if sum_path.is_file():
                try:
                    parsed_sum = json.loads(sum_path.read_text(encoding="utf-8"))
                    if isinstance(parsed_sum, dict):
                        summary_obj = parsed_sum
                        final_summary_present = True
                    else:
                        summary_artifact_error = f"{expected_summary_name} is not a JSON object"
                except Exception as sexc:
                    summary_artifact_error = f"failed to parse {expected_summary_name}: {sexc}"
        teardown_s = time.monotonic() - t_tear
        pre_commit_container_ns = max(0, time.monotonic_ns() - t_alloc_start_ns)
        pre_commit_container_s = pre_commit_container_ns / 1_000_000_000.0
        job_ok = (
            ticket_claimed
            and driver_rc == 0
            and driver_timed_out is False
            and final_summary_present is True
            and fatal_error is None
            and driver_pg_verified_dead is True
            and sglang_pg_verified_dead is True
            and teardown_error is None
        )
        receipt = {
            "mode": mode,
            "attempt_id": attempt_id,
            "ticket_claimed_by_this_container": ticket_claimed,
            "authority_code_sha256": authority_code_sha256,
            "amendment_id": amendment_id,
            "regime": regime,
            "num_workers": num_workers,
            "full_max_gen_tokens": full_max_gen_tokens,
            "max_allocation_minutes": max_allocation_minutes,
            "teardown_reserve_s": TEARDOWN_RESERVE_S,
            "alloc_start_utc": alloc_start_utc,
            "driver_start_utc": driver_start_utc,
            "pre_commit_utc": _utc_now_iso(),
            "admission_ticket": {k: v for k, v in ticket_info.items() if k != "ticket_token"},
            "hardware": hw_info,
            "model_attestation": model_attestation,
            "dev_only_tar_extraction": tar_extract_info,
            "pre_boot_manifest_hashes": pre_boot_manifest_hashes,
            "sglang_cmd": sgl_cmd,
            "driver_cmd": driver_cmd,
            "unpack_s": round(unpack_s, 2),
            "sglang_boot_s": round(sgl_boot_s, 2),
            "watchdog_driver_cap_s": round(watchdog_cap_s, 2),
            "driver_rc": driver_rc,
            "driver_timed_out": driver_timed_out,
            "expected_summary_artifact": expected_summary_name,
            "final_summary_present": final_summary_present,
            "summary_artifact_error": summary_artifact_error,
            "driver_elapsed_s": round(driver_elapsed_s, 2),
            "driver_pg_verified_dead": driver_pg_verified_dead,
            "sglang_pg_verified_dead": sglang_pg_verified_dead,
            "teardown_s": round(teardown_s, 2),
            "teardown_error": teardown_error,
            "pre_commit_container_ns": pre_commit_container_ns,
            "pre_commit_container_s": pre_commit_container_s,
            "modal_app_id": container_modal_app_id,
            "fatal_error": fatal_error,
            "local_invocation_meta": invocation_meta or {},
            "ok": job_ok,
        }
        # Owner-only, independently guarded persistence steps!
        if ticket_claimed:
            if out_dir_created:
                try:
                    _atomic_write_json(out_dir / "modal_invocation_receipt.json", receipt)
                except Exception as rexc:
                    receipt["receipt_write_error"] = str(rexc)
                    receipt["ok"] = False
            # Re-sample allocation duration AFTER writing modal_invocation_receipt.json and
            # immediately BEFORE writing the terminal marker so receipt-write work is covered
            # by exact container nanoseconds (fixes S2-R27 P0-1)!
            marker_container_ns = max(pre_commit_container_ns, time.monotonic_ns() - t_alloc_start_ns)
            marker_container_s = marker_container_ns / 1_000_000_000.0
            marker_terminal_utc = _utc_now_iso()
            receipt["pre_commit_container_ns"] = marker_container_ns
            receipt["pre_commit_container_s"] = marker_container_s
            receipt["terminal_utc"] = marker_terminal_utc
            try:
                write_volume_terminal_marker(
                    guard_root,
                    attempt_id,
                    {
                        "version": TERMINAL_MARKER_VERSION,
                        "attempt_id": attempt_id,
                        "mode": mode,
                        "owner_claimed": True,
                        "alloc_start_utc": alloc_start_utc,
                        "terminal_utc": marker_terminal_utc,
                        "ok": receipt["ok"],
                        "driver_rc": driver_rc,
                        "driver_timed_out": driver_timed_out,
                        "final_summary_present": final_summary_present,
                        "pre_commit_container_ns": marker_container_ns,
                        "pre_commit_container_s": marker_container_s,
                        "modal_app_id": container_modal_app_id,
                        "fatal_error": fatal_error,
                        "driver_pg_verified_dead": driver_pg_verified_dead,
                        "sglang_pg_verified_dead": sglang_pg_verified_dead,
                        "teardown_error": teardown_error,
                    },
                )
            except Exception as mexc:
                receipt["terminal_marker_error"] = str(mexc)
                receipt["ok"] = False
            try:
                cache_vol.commit()
            except Exception as cexc:
                receipt["volume_commit_error"] = str(cexc)
                receipt["ok"] = False
            post_commit_container_ns = max(marker_container_ns, time.monotonic_ns() - t_alloc_start_ns)
            receipt["post_commit_container_ns"] = post_commit_container_ns
            receipt["post_commit_container_s"] = post_commit_container_ns / 1_000_000_000.0

    if summary_obj is not None:
        receipt["summary"] = summary_obj
    return receipt


@app.function(
    image=h100_image,
    gpu="H100!",
    cpu=CONTAINER_CPU,
    memory=CONTAINER_MEM_MIB,
    volumes={"/cache": cache_vol},
    timeout=PREFLIGHT_PLATFORM_TIMEOUT_S,  # 600s (10 min exact platform exposure!)
)
def run_preflight_h100(
    attempt_id: str,
    ticket_token: str,
    regime: str = REQUIRED_PATH_D_REGIME,
    max_allocation_minutes: int = HARD_MAX_PREFLIGHT_ALLOC_MIN,
    invocation_meta: dict | None = None,
) -> dict:
    if not attempt_id or not re.fullmatch(r"[A-Za-z0-9_-]{4,96}", attempt_id):
        raise ValueError(f"Remote preflight refused: invalid attempt_id={attempt_id!r}.")
    validate_launch_limits(
        mode="preflight",
        max_allocation_minutes=max_allocation_minutes,
        max_budget_usd=HARD_MAX_PATH_D_BUDGET_USD,
        num_workers=4,
        regime=regime,
        amendment_id="",
    )
    return _run_h100_job(
        mode="preflight",
        attempt_id=attempt_id,
        ticket_token=ticket_token,
        regime=regime,
        max_allocation_minutes=max_allocation_minutes,
        num_workers=4,
        step_timeout_s=120.0,
        task_timeout_s=300.0,
        invocation_meta=invocation_meta,
    )


@app.function(
    image=h100_image,
    gpu="H100!",
    cpu=CONTAINER_CPU,
    memory=CONTAINER_MEM_MIB,
    volumes={"/cache": cache_vol},
    timeout=PATH_D_PLATFORM_TIMEOUT_S,  # 6840s (114 min = $8.9536 <= $9.00 exact platform exposure!)
)
def run_path_d_h100(
    attempt_id: str,
    ticket_token: str,
    regime: str = REQUIRED_PATH_D_REGIME,
    max_allocation_minutes: int = HARD_MAX_PATH_D_ALLOC_MIN,
    num_workers: int = REQUIRED_PATH_D_WORKERS,
    step_timeout_s: float = 180.0,
    task_timeout_s: float = 1200.0,
    amendment_id: str = REQUIRED_PATH_D_AMENDMENT_ID,
    anchor_phase1b_rel: str = "phase1b_dev_v3",
    invocation_meta: dict | None = None,
) -> dict:
    if not attempt_id or not re.fullmatch(r"[A-Za-z0-9_-]{4,96}", attempt_id):
        raise ValueError(f"Remote Path D refused: invalid attempt_id={attempt_id!r}.")
    validate_launch_limits(
        mode="path_d_pilot",
        max_allocation_minutes=max_allocation_minutes,
        max_budget_usd=HARD_MAX_PATH_D_BUDGET_USD,
        num_workers=num_workers,
        regime=regime,
        amendment_id=amendment_id,
    )
    return _run_h100_job(
        mode="path_d_pilot",
        attempt_id=attempt_id,
        ticket_token=ticket_token,
        regime=regime,
        max_allocation_minutes=max_allocation_minutes,
        num_workers=num_workers,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        full_max_gen_tokens=4096,
        amendment_id=amendment_id,
        anchor_phase1b_rel=anchor_phase1b_rel,
        invocation_meta=invocation_meta,
    )


@app.function(
    image=h100_image,
    gpu="H100!",
    cpu=CONTAINER_CPU,
    memory=CONTAINER_MEM_MIB,
    volumes={"/cache": cache_vol},
    timeout=PATH_E_PLATFORM_TIMEOUT_S,  # 4920s (82 min = $6.4403 <= $9.00 exact platform exposure!)
)
def run_path_e_h100(
    attempt_id: str,
    ticket_token: str,
    regime: str = REQUIRED_PATH_E_REGIME,
    max_allocation_minutes: int = HARD_MAX_PATH_E_ALLOC_MIN,
    num_workers: int = REQUIRED_PATH_E_WORKERS,
    step_timeout_s: float = 180.0,
    task_timeout_s: float = 1200.0,
    amendment_id: str = REQUIRED_PATH_E_AMENDMENT_ID,
    anchor_phase1b_rel: str = "phase1b_dev_v3",
    invocation_meta: dict | None = None,
) -> dict:
    if not attempt_id or not re.fullmatch(r"[A-Za-z0-9_-]{4,96}", attempt_id):
        raise ValueError(f"Remote Path E refused: invalid attempt_id={attempt_id!r}.")
    validate_launch_limits(
        mode="path_e_pilot",
        max_allocation_minutes=max_allocation_minutes,
        max_budget_usd=HARD_MAX_PATH_D_BUDGET_USD,
        num_workers=num_workers,
        regime=regime,
        amendment_id=amendment_id,
    )
    return _run_h100_job(
        mode="path_e_pilot",
        attempt_id=attempt_id,
        ticket_token=ticket_token,
        regime=regime,
        max_allocation_minutes=max_allocation_minutes,
        num_workers=num_workers,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        full_max_gen_tokens=4096,
        amendment_id=amendment_id,
        anchor_phase1b_rel=anchor_phase1b_rel,
        invocation_meta=invocation_meta,
    )


@app.function(
    image=h100_image,
    gpu="H100!",
    cpu=CONTAINER_CPU,
    memory=CONTAINER_MEM_MIB,
    volumes={"/cache": cache_vol},
    timeout=PATH_E_RESUME_PLATFORM_TIMEOUT_S,  # 6480s (108 min = $8.4824 <= $9.00 exact platform exposure!)
)
def run_path_e_resume_h100(
    attempt_id: str,
    ticket_token: str,
    regime: str = REQUIRED_PATH_E_REGIME,
    max_allocation_minutes: int = HARD_MAX_PATH_E_RESUME_ALLOC_MIN,
    num_workers: int = REQUIRED_PATH_E_WORKERS,
    step_timeout_s: float = 180.0,
    task_timeout_s: float = 1200.0,
    amendment_id: str = REQUIRED_PATH_E_AMENDMENT_ID,
    anchor_phase1b_rel: str = "phase1b_dev_v3",
    resume_cal_rel: str = "",
    invocation_meta: dict | None = None,
) -> dict:
    if not attempt_id or not re.fullmatch(r"[A-Za-z0-9_-]{4,96}", attempt_id):
        raise ValueError(f"Remote Path E resume refused: invalid attempt_id={attempt_id!r}.")
    validate_launch_limits(
        mode="path_e_resume",
        max_allocation_minutes=max_allocation_minutes,
        max_budget_usd=HARD_MAX_CUMULATIVE_BUDGET_USD,
        num_workers=num_workers,
        regime=regime,
        amendment_id=amendment_id,
    )
    return _run_h100_job(
        mode="path_e_resume",
        attempt_id=attempt_id,
        ticket_token=ticket_token,
        regime=regime,
        max_allocation_minutes=max_allocation_minutes,
        num_workers=num_workers,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        full_max_gen_tokens=4096,
        amendment_id=amendment_id,
        anchor_phase1b_rel=anchor_phase1b_rel,
        resume_cal_rel=resume_cal_rel,
        invocation_meta=invocation_meta,
    )


@app.function(
    image=h100_image,
    cpu=4.0,
    memory=16384,
    volumes={"/cache": cache_vol},
    timeout=300,
)
def debug_appworld_venv_cpu() -> dict:
    """
    Zero-GPU real-AppWorld integrity proof inside the exact H100 image (hardened per S2-R2 through S2-R5):
      - Verifies ALL 9 frozen Qwen3-8B model/shard SHA-256s + exact chat `template_sha256`
      - Exercises TRUE DEFAULT-DENY `extract_dev_only_appworld_tar` (`PurePosixPath.parts` + `O_EXCL`)
      - Verifies Volume historical Phase-1b JSONL SHA-256s & 19-family ranked manifest SHA-256
      - Runs 2-phase barrier Python+DB isolation probe (`raw_transcripts_identical`, `tgc_pass == 0`) AND
        same-PID AppWorld close->reopen DB reset (`appworld_db_state_v3`)!
      - Exercises NON-EMPTY prefix replay (5-6 turns!) AND live C3 working-memory compaction on real AppWorld `23cf851_1`
        (scripted mock HTTP server; proves AppWorld plumbing/reset/replay/C3, NOT live SGLang/H100 behavior).
    """
    sys.path.insert(0, "/workspace")
    from gateaudit.live_sglang import prepare_verified_dev_appworld_dir
    from scripts.h100_driver import (
        FROZEN_PATH_D_MANIFEST,
        verify_path_d_cpu_manifest,
        verify_path_e_cpu_manifest,
    )

    model_att = _verify_pinned_model_dir(pathlib.Path("/cache/hf/qwen3-8b-b968826"))
    manifest_hashes = verify_path_d_cpu_manifest(
        amendment_id=REQUIRED_PATH_D_AMENDMENT_ID,
        regime=REQUIRED_PATH_D_REGIME,
        num_workers=REQUIRED_PATH_D_WORKERS,
        anchor_phase1b_dir=pathlib.Path("/cache/results/phase1b_dev_v3"),
    )
    path_e_manifest_hashes = verify_path_e_cpu_manifest(
        amendment_id=REQUIRED_PATH_E_AMENDMENT_ID,
        regime=REQUIRED_PATH_E_REGIME,
        num_workers=REQUIRED_PATH_E_WORKERS,
        anchor_phase1b_dir=pathlib.Path("/cache/results/phase1b_dev_v3"),
    )
    local_aw = pathlib.Path("/tmp/appworld_local")
    tar_info, ranked_sha = prepare_verified_dev_appworld_dir(
        pathlib.Path("/cache/appworld_data.tar"),
        local_aw,
        expected_dev_task_ids_sha256=FROZEN_PATH_D_MANIFEST["dev_task_ids_sha256"],
        expected_extracted_content_sha256=FROZEN_PATH_D_MANIFEST["dev_extracted_content_sha256"],
        expected_ranked_families_sha256=FROZEN_PATH_D_MANIFEST["dev_ranked_families_sha256"],
    )

    probe_script = (
        "import json, pathlib, sys, threading\n"
        "from dataclasses import replace\n"
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
        "sys.path.insert(0, '/workspace')\n"
        "import appworld, transformers\n"
        "assert appworld.__version__ == '0.1.3.post1' and transformers.__version__ == '4.51.3'\n"
        "from gateaudit.appworld_pool import IsolatedAppWorldPool, APPWORLD_DB_STATE_DIGEST_VERSION\n"
        "from gateaudit.forking import verify_fork_equivalence\n"
        "from gateaudit.harnesses import HuggingFaceChatTokenizerAdapter, PINNED_QWEN3_REVISION, compute_harness_roster_sha256\n"
        "from gateaudit.live_sglang import (\n"
        "    SGLangHTTPClient, load_real_appworld_tasks, make_v2_full_harnesses,\n"
        "    make_path_d_scaffold_harnesses, make_path_e_harnesses, verify_distinct_turn1_prompts,\n"
        "    run_parallel_independent_cohort, run_parallel_forked_cohort, compute_parser_sha256,\n"
        ")\n"
        "from scripts.h100_driver import (\n"
        "    run_checked_isolation_and_reset_probe, FROZEN_PATH_D_MANIFEST,\n"
        "    FROZEN_PATH_E_MANIFEST, verify_path_e_turn1_prefix_structure,\n"
        ")\n"
        "root = pathlib.Path('/tmp/appworld_local')\n"
        "with IsolatedAppWorldPool(num_workers=4, backend='appworld', appworld_data_root=root) as pool:\n"
        "    iso = run_checked_isolation_and_reset_probe(pool, '0d8a4ee_1', backend='appworld', appworld_root=root)\n"
        "    assert iso['all_passed'] is True, iso\n"
        "    assert iso['checks']['identical_raw_unstripped_transcripts'] is True\n"
        "    assert iso['checks']['identical_controlled_tgc'] is True\n"
        "    assert iso['digest_kinds']['a'] == APPWORLD_DB_STATE_DIGEST_VERSION\n"
        "    assert iso['same_pid_appworld_db_reset']['db_restored_exact'] is True\n"
        "    from scripts.h100_driver import load_pinned_qwen3_tokenizer\n"
        "    tok = load_pinned_qwen3_tokenizer(pathlib.Path('/cache/hf/qwen3-8b-b968826'))\n"
        "    hf_tok = tok._tok\n"
        "    assert tok.vocab_size == 151936, tok.vocab_size\n"
        "    assert tok.template_sha256 == FROZEN_PATH_D_MANIFEST['template_sha256']\n"
        "    all_dev = load_real_appworld_tasks(root, split='dev', expected_task_ids_sha256=FROZEN_PATH_D_MANIFEST['dev_task_ids_sha256'])\n"
        "    assert len(all_dev) == 57\n"
        "    tasks = tuple(t for t in all_dev if t.family_id == '23cf851')\n"
        "    s_h = make_path_d_scaffold_harnesses(mode='full')\n"
        "    r_f = make_path_e_harnesses(mode='full')\n"
        "    r_p = make_path_e_harnesses(mode='p1')\n"
        "    t1_hashes = verify_distinct_turn1_prompts(all_dev, s_h, tok)\n"
        "    pe_t1 = verify_path_e_turn1_prefix_structure(all_dev, r_f, r_p, tok)\n"
        "    assert len(t1_hashes) == 57 and len(pe_t1) == 57\n"
        "    assert compute_parser_sha256() == FROZEN_PATH_D_MANIFEST['parser_sha256']\n"
        "    assert compute_harness_roster_sha256(s_h) == FROZEN_PATH_D_MANIFEST['s_full_roster_sha256']\n"
        "    assert compute_harness_roster_sha256(r_f) == FROZEN_PATH_E_MANIFEST['r_full_roster_sha256']\n"
        "    assert compute_harness_roster_sha256(r_p) == FROZEN_PATH_E_MANIFEST['r_p1_roster_sha256']\n"
        "    seen_p = []\n"
        "    lock = threading.Lock()\n"
        "    class _H(BaseHTTPRequestHandler):\n"
        "        def log_message(self, *a): return\n"
        "        def do_GET(self):\n"
        "            self.send_response(200); self.end_headers(); self.wfile.write(b'{\"status\":\"ok\"}')\n"
        "        def do_POST(self):\n"
        "            n = int(self.headers.get('Content-Length', '0'))\n"
        "            req = json.loads(self.rfile.read(n).decode() or '{}')\n"
        "            if self.path == '/flush_cache':\n"
        "                with lock: seen_p.clear()\n"
        "                self.send_response(200); self.end_headers(); self.wfile.write(b'{\"flushed\":true}')\n"
        "                return\n"
        "            in_ids = tuple(req['input_ids'])\n"
        "            with lock:\n"
        "                best = 0\n"
        "                for prev in seen_p:\n"
        "                    k = 0\n"
        "                    while k < min(len(prev), len(in_ids)) and prev[k] == in_ids[k]: k += 1\n"
        "                    best = max(best, k)\n"
        "                seen_p.append(in_ids)\n"
        "                dec = hf_tok.decode(list(in_ids), skip_special_tokens=False)\n"
        "                if 'GATEAUDIT_DISJOINT_RADIX_FLUSH_PROBE_SENTINEL_V1' in dec:\n"
        "                    txt = 'READY'\n"
        "                elif 'Produce a concise factual working-memory summary' in dec:\n"
        "                    txt = 'SUMMARY: completed prior steps.'\n"
        "                else:\n"
        "                    nt = dec.count('<tool_response>')\n"
        "                    if '[MASKED_TOOL_OUTPUT' in dec and nt < 6:\n"
        "                        txt = '<think>masked</think>\\n```python\\nprint(\\'MASKED_STEP\\')\\n```'\n"
        "                    elif nt < 5:\n"
        "                        txt = f'<think>step {nt+1}</think>\\n```python\\nx = {nt+1}\\nprint(\\'STEP_OUT_\\', x, \\'A\\' * 60)\\n```'\n"
        "                    else:\n"
        "                        txt = '<think>done</think>\\nTASK_COMPLETE'\n"
        "                out_ids = hf_tok.encode(txt, add_special_tokens=False) or [1]\n"
        "            out_obj = {'text': txt, 'output_ids': out_ids, 'meta_info': {\n"
        "                'prompt_tokens': len(in_ids), 'completion_tokens': len(out_ids), 'cached_tokens': best,\n"
        "                'finish_reason': {'type': 'stop'}, 'total_retractions': 0,\n"
        "            }}\n"
        "            raw = json.dumps(out_obj).encode()\n"
        "            self.send_response(200); self.send_header('Content-Type','application/json')\n"
        "            self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)\n"
        "    srv = ThreadingHTTPServer(('127.0.0.1', 0), _H)\n"
        "    threading.Thread(target=srv.serve_forever, daemon=True).start()\n"
        "    try:\n"
        "        cli = SGLangHTTPClient(f'http://127.0.0.1:{srv.server_port}', tokenizer=tok)\n"
        "        fproof = cli.verify_flush_with_sentinel(tok)\n"
        "        base_h = make_v2_full_harnesses(max_steps=7, max_generation_tokens=4096)\n"
        "        c_h = tuple(replace(h, compaction_trigger_tokens=100, compaction_keep_recent=2) if h.strategy == 'working_memory' else h for h in base_h)\n"
        "        cli.verify_flush_with_sentinel(tok)\n"
        "        im = run_parallel_independent_cohort(pool=pool, tasks=tasks[:1], harnesses=c_h, tokenizer=tok, llm=cli, expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION)\n"
        "        cli.verify_flush_with_sentinel(tok)\n"
        "        fm = run_parallel_forked_cohort(pool=pool, tasks=tasks[:1], harnesses=c_h, tokenizer=tok, llm=cli, expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION)\n"
        "        rep = verify_fork_equivalence(im.summaries_by_task_id[tasks[0].task_id], fm.summaries_by_task_id[tasks[0].task_id], require_full_state_digest=False, expected_roster=c_h)\n"
        "        assert rep.verdict == 'equivalent' and rep.equivalence_scope == 'canonical_appworld_db_and_transcript', rep\n"
        "        max_rep_ver = max(tr.fork_replay_verified for tr in fm.summaries_by_task_id[tasks[0].task_id].traces.values())\n"
        "        assert max_rep_ver >= 1\n"
        "        assert fm.total_summarizer_calls >= 1\n"
        "        print(json.dumps({\n"
        "            'iso_passed': iso['all_passed'], 'raw_transcripts_identical': iso['checks']['identical_raw_unstripped_transcripts'],\n"
        "            'same_pid_reset': iso['same_pid_appworld_db_reset']['db_restored_exact'],\n"
        "            'digest_kind': APPWORLD_DB_STATE_DIGEST_VERSION, 'flush_verified': fproof['verified_eviction'],\n"
        "            'fork_scope': rep.equivalence_scope, 'calls_saved': rep.llm_calls_saved,\n"
        "            'max_fork_replay_verified': max_rep_ver, 'c3_summarizer_calls': fm.total_summarizer_calls,\n"
        "            'all_57_dev_turn1_distinct': len(t1_hashes) == 57,\n"
        "            'model_vocab_size': tok.vocab_size,\n"
        "            'tokenizer_len': len(hf_tok),\n"
        "            'manifest_parser_sha256': compute_parser_sha256(),\n"
        "            'manifest_s_full_roster_sha256': compute_harness_roster_sha256(s_h),\n"
        "        }))\n"
        "    finally:\n"
        "        srv.shutdown(); srv.server_close()\n"
    )
    out = subprocess.check_output(
        ["/opt/appworld-venv/bin/python", "-c", probe_script],
        cwd="/workspace",
        text=True,
    )
    res = json.loads(out.strip().splitlines()[-1])
    res["modal_app_id"] = _resolve_container_modal_app_id()
    res["probe_scope_note"] = "Real AppWorld 0.1.3.post1 + pinned Qwen3-8B weights/tokenizer on CPU; scripted mock HTTP server (not live SGLang/H100)."
    res["dev_only_tar_extraction"] = tar_info
    res["dev_ranked_families_sha256"] = ranked_sha
    res["model_attestation"] = model_att
    res["volume_manifest_hashes"] = manifest_hashes
    res["volume_path_e_manifest_hashes"] = path_e_manifest_hashes
    print("DEBUG_CPU_OUT:", json.dumps(res), flush=True)
    return res


def reconcile_saved_attempt(
    attempt_id: str,
    *,
    receipt_path: pathlib.Path | None = None,
    archive_suffix: str = "_post_hour_reconciled",
) -> dict:
    """
    Reconcile an already-terminated local attempt receipt against closed-hour Modal billing
    and the deployed Spend Authority WITHOUT launching any new GPU/ephemeral Modal container.
    """
    if not attempt_id or "/" in attempt_id or "\\" in attempt_id or ".." in attempt_id:
        raise ValueError(f"Invalid attempt_id: {attempt_id!r}")
    from decimal import Decimal
    from fractions import Fraction
    from gateaudit.spend_guard import AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR
    local_out = receipt_path or (REPO_ROOT / "runs" / "modal_h100" / f"{attempt_id}_result.json")
    if not local_out.is_file():
        raise FileNotFoundError(f"Saved attempt receipt not found: {local_out}")
    res = json.loads(local_out.read_text(encoding="utf-8"))
    if res.get("attempt_id") != attempt_id:
        raise RuntimeError(f"Receipt attempt_id mismatch: {res.get('attempt_id')!r} != {attempt_id!r}")

    meta = res.get("local_invocation_meta") or {}
    account_res = meta.get("account_reservation") or {}
    billing_pre = meta.get("billing_pre_launch")
    if not isinstance(billing_pre, dict):
        raise RuntimeError(f"Saved receipt {local_out} missing local_invocation_meta.billing_pre_launch.")
    modal_app_id = res.get("modal_app_id")
    if type(modal_app_id) is not str or not modal_app_id.strip():
        raise RuntimeError(f"Saved receipt {local_out} missing non-empty modal_app_id.")
    run_started_utc = res.get("run_started_utc")
    run_finished_utc = res.get("run_finished_utc")
    if type(run_started_utc) is not str or type(run_finished_utc) is not str:
        raise RuntimeError(f"Saved receipt {local_out} missing run_started_utc/run_finished_utc.")

    authority_fn = _get_deployed_spend_authority()
    verified_auth_sha, _ = _verify_deployed_authority_revision(
        authority_fn, REPO_ROOT / "scripts" / "spend_authority.py"
    )
    eff_rate_dec = Decimal(str(account_res.get("effective_rate_usd_hr_exact", AUTHORITATIVE_MIN_ALL_IN_RATE_USD_HR)))
    auth_proj_dec = Decimal(str(account_res["projected_max_usd"]))
    eff_bud = Decimal(str(meta.get("effective_budget_cap_usd", HARD_MAX_PATH_D_BUDGET_USD)))
    prior_committed_before = account_res.get("cumulative_committed_before_usd", "0")

    clean_owner_stop = bool(
        res.get("ticket_claimed_by_this_container") is True
        and res.get("driver_pg_verified_dead") is True
        and res.get("sglang_pg_verified_dead") is True
        and not res.get("teardown_error")
    )
    if not clean_owner_stop:
        raise RuntimeError(
            f"Refusing closed-hour settlement on {attempt_id!r}: receipt does not establish clean_owner_stop."
        )
    if (
        res.get("ok") is True
        and res.get("driver_timed_out") is False
        and res.get("final_summary_present") is True
    ):
        requested_status = "completed_ok"
    else:
        requested_status = "failed_verified_stopped"

    container_dur_fr = Fraction(0)
    if type(res.get("post_commit_container_ns")) is int and res["post_commit_container_ns"] > 0:
        container_dur_fr = max(container_dur_fr, Fraction(res["post_commit_container_ns"], 1_000_000_000))
    if type(res.get("pre_commit_container_ns")) is int and res["pre_commit_container_ns"] > 0:
        container_dur_fr = max(container_dur_fr, Fraction(res["pre_commit_container_ns"], 1_000_000_000))
    if container_dur_fr <= 0:
        raise RuntimeError(f"Saved receipt {local_out} missing positive container monotonic nanosecond duration.")
    container_min_cost_dec = compute_duration_cost_exact(container_dur_fr, eff_rate_dec)[1]

    billing_post_obj, billing_post_err = _query_post_run_modal_billing_summary_and_rates()
    billing_report_rows, billing_report_err = _query_modal_billing_report(run_started_utc[:10])
    att_res_start = res.get("alloc_start_utc")
    att_res_end = res.get("terminal_utc") or res.get("pre_commit_utc")
    mode_rec = str(res.get("mode") or "path_d_pilot")
    overage_rec = HARD_MAX_AUTHORIZED_OVERAGE_USD if mode_rec == "path_e_resume" else 0.0
    observed_cost_dec = apply_post_run_billing_compliance(
        res,
        billing_pre=billing_pre,
        billing_post=billing_post_obj,
        billing_error=billing_post_err,
        observed_cost=container_min_cost_dec,
        auth_projected_max_usd=auth_proj_dec,
        app_id=modal_app_id,
        run_started_utc=run_started_utc,
        run_finished_utc=run_finished_utc,
        resource_window_started_utc=att_res_start,
        resource_window_finished_utc=att_res_end,
        billing_report_rows=billing_report_rows,
        billing_report_error=billing_report_err,
        container_min_cost_usd=container_min_cost_dec,
        cumulative_committed_before_usd=prior_committed_before,
        cumulative_budget_ceiling_usd=eff_bud,
        authorized_overage_usd=overage_rec,
    )
    if res.get("billing_attributed_qualifying_compute_cost_exact") is not None:
        from gateaudit.spend_guard import _exact_fraction_to_decimal, _parse_strict_iso_utc as _psiu
        _post_fr = Fraction(Decimal(str(res["billing_attributed_qualifying_compute_cost_exact"])))
        _upper_fr = Fraction(container_min_cost_dec)
        if att_res_start and run_finished_utc:
            _end_dt = _psiu(run_finished_utc, "rf")
            if att_res_end and _psiu(att_res_end, "re") > _end_dt:
                _end_dt = _psiu(att_res_end, "re")
            _w_s = max(0, int((_end_dt - _psiu(att_res_start, "as")).total_seconds())) + 1
            _upper_fr = max(_upper_fr, Fraction(_w_s) * Fraction(eff_rate_dec) / Fraction(3600))
        _unres_fr = max(Fraction(0), _upper_fr - _post_fr)
        observed_cost_dec = max(observed_cost_dec, _exact_fraction_to_decimal(_post_fr + _unres_fr))
    res["estimated_run_cost_exact"] = str(observed_cost_dec)
    res["estimated_run_cost_usd"] = float(_ceil_usd4(observed_cost_dec))
    res["cost_estimate_basis"] = (
        "authority_verified_closed_hour_provider_billing"
        if res.get("billing_compliance_passed") is True
        else "max_of_duration_quote_and_workspace_metered_delta_not_attempt_invoice"
    )
    res["reconciled_utc"] = _utc_now_iso()
    note_txt = (
        f"closed_hour_reconcile: billing_compliance={res.get('billing_compliance_status')}"
        + (f": {res.get('billing_compliance_reason')}" if res.get("billing_compliance_reason") else "")
    )
    billing_evidence_payload = {
        "attempt_id": attempt_id,
        "app_id": modal_app_id,
        "billing_pre": billing_pre,
        "billing_post": billing_post_obj,
        "billing_error": billing_post_err,
        "billing_report_rows": billing_report_rows,
        "billing_report_error": billing_report_err,
        "run_started_utc": run_started_utc,
        "run_finished_utc": run_finished_utc,
        "resource_window_started_utc": att_res_start,
        "resource_window_finished_utc": att_res_end,
        "container_min_cost_usd": str(container_min_cost_dec),
        "post_commit_container_ns": res.get("post_commit_container_ns"),
    }
    auth_rec = authority_fn.remote(
        "reconcile",
        attempt_id=attempt_id,
        requested_status=requested_status,
        observed_cost_usd=str(observed_cost_dec),
        note=note_txt,
        expected_authority_code_sha256=verified_auth_sha,
        billing_status=res.get("billing_compliance_status"),
        billing_evidence=billing_evidence_payload,
    )
    _verify_deployed_authority_revision(
        authority_fn, REPO_ROOT / "scripts" / "spend_authority.py", existing_response=auth_rec
    )
    res["account_ledger_reconciliation"] = auth_rec["reconciliation"]
    res.pop("account_ledger_reconciliation_error", None)
    _atomic_write_json(local_out, res)
    if archive_suffix:
        archive_out = local_out.with_name(f"{attempt_id}{archive_suffix}.json")
        _atomic_write_json(archive_out, res)
    print(f"=== CLOSED-HOUR RECONCILED RECEIPT SAVED: {local_out} ===")
    print(
        json.dumps(
            {
                "attempt_id": attempt_id,
                "status": auth_rec["reconciliation"].get("status"),
                "billing_status": auth_rec["reconciliation"].get("billing_status"),
                "billing_authority_verified": auth_rec["reconciliation"].get("billing_authority_verified"),
                "reconciled_cost_usd": auth_rec["reconciliation"].get("reconciled_cost_usd"),
                "reconciled_cost_usd_exact": auth_rec["reconciliation"].get("reconciled_cost_usd_exact"),
                "billing_posted_attributed_cost_exact": auth_rec["reconciliation"].get(
                    "billing_posted_attributed_cost_exact"
                ),
                "billing_unresolved_allocation_exposure_exact": auth_rec["reconciliation"].get(
                    "billing_unresolved_allocation_exposure_exact"
                ),
                "cumulative_committed_usd": auth_rec["reconciliation"].get("cumulative_committed_usd"),
            },
            indent=2,
        )
    )
    return res


@app.local_entrypoint()
def main(
    mode: str = "debug_cpu",
    regime: str = REQUIRED_PATH_D_REGIME,
    max_allocation_minutes: int = HARD_MAX_PATH_D_ALLOC_MIN,
    max_budget_usd: float = HARD_MAX_PATH_D_BUDGET_USD,
    num_workers: int = REQUIRED_PATH_D_WORKERS,
    step_timeout_s: float = 180.0,
    task_timeout_s: float = 1200.0,
    run_tag: str = "",
    amendment_id: str = REQUIRED_PATH_D_AMENDMENT_ID,
    anchor_phase1b_rel: str = "phase1b_dev_v3",
    resume_cal_rel: str = "",
):
    if mode == "reconcile":
        if not run_tag.strip():
            raise ValueError("mode='reconcile' requires --run-tag <attempt_id>.")
        reconcile_saved_attempt(run_tag.strip())
        return
    if mode == "upgrade_ceiling":
        authority_fn_upg = _get_deployed_spend_authority()
        auth_sha_upg, _ = _verify_deployed_authority_revision(
            authority_fn_upg, REPO_ROOT / "scripts" / "spend_authority.py"
        )
        upg_resp = authority_fn_upg.remote("upgrade_ceiling", expected_authority_code_sha256=auth_sha_upg)
        print("=== UPGRADED LEDGER CUMULATIVE CEILING ===", json.dumps(upg_resp["ledger"], indent=2))
        return
    if mode == "debug_cpu":
        authority_fn_dbg = _get_deployed_spend_authority()
        auth_sha_dbg, auth_status_dbg = _verify_deployed_authority_revision(
            authority_fn_dbg, REPO_ROOT / "scripts" / "spend_authority.py"
        )
        billing_dbg = _query_verified_modal_billing(
            platform_timeout_s=PATH_E_RESUME_PLATFORM_TIMEOUT_S,
            authorized_overage_usd=HARD_MAX_AUTHORIZED_OVERAGE_USD,
        )
        billing_summary_p = REPO_ROOT / "runs" / "modal_h100" / "modal_billing_summary_pre_path_d.json"
        _atomic_write_json(billing_summary_p, billing_dbg)
        res = debug_appworld_venv_cpu.remote()
        out_p = REPO_ROOT / "runs" / "modal_h100" / "debug_cpu_integrity_receipt.json"
        res["verified_utc"] = _utc_now_iso()
        res["deployed_spend_authority"] = {
            "app_name": AUTHORITY_APP_NAME,
            "fn_name": AUTHORITY_FN_NAME,
            "verified_authority_code_sha256": auth_sha_dbg,
            "ledger_version": auth_status_dbg.get("ledger", {}).get("version"),
            "ledger_bootstrapped_utc": auth_status_dbg.get("ledger", {}).get("bootstrapped_utc"),
            "ledger_attempts_count": len(auth_status_dbg.get("ledger", {}).get("attempts", {})),
        }
        res["billing_summary_receipt"] = {
            "path": "runs/modal_h100/modal_billing_summary_pre_path_d.json",
            "queried_utc": billing_dbg["queried_utc"],
            "metered_cost_usd": billing_dbg["metered_cost_usd"],
            "credits_used_usd": billing_dbg["credits_used_usd"],
            "billed_cost_usd": billing_dbg["billed_cost_usd"],
            "remaining_free_credit_est_usd": billing_dbg["remaining_free_credit_est_usd"],
            "container_all_in_rate_usd_hr": billing_dbg["rates_usd_per_hr"]["container_all_in"],
        }
        res["git_provenance"] = _local_git_provenance()
        _atomic_write_json(out_p, res)
        print(f"=== DEBUG CPU REAL-APPWORLD PASSED (receipt: {out_p}) ===", json.dumps(res, indent=2))
        return

    if mode not in BILLABLE_MODES:
        raise ValueError(
            f"Unsupported mode {mode!r}; expected debug_cpu | preflight | path_d_pilot | path_e_pilot."
        )

    # 1. Fail-closed parameter, ceiling, AND local pure-CPU frozen manifest verification BEFORE billing/dispatch!
    eff_mins, eff_bud = validate_launch_limits(
        mode=mode,
        max_allocation_minutes=max_allocation_minutes,
        max_budget_usd=max_budget_usd,
        num_workers=num_workers,
        regime=regime,
        amendment_id=amendment_id,
    )
    local_manifest_hashes: dict = {}
    if mode in ("path_d_pilot", "path_e_pilot", "path_e_resume"):
        local_anchor_dir = REPO_ROOT / "runs" / "modal_h100" / anchor_phase1b_rel.strip()
        if mode == "path_d_pilot":
            from scripts.h100_driver import verify_path_d_cpu_manifest

            local_manifest_hashes = verify_path_d_cpu_manifest(
                amendment_id=amendment_id,
                regime=regime,
                num_workers=num_workers,
                anchor_phase1b_dir=(local_anchor_dir if local_anchor_dir.is_dir() else None),
            )
        else:
            from scripts.h100_driver import verify_path_e_cpu_manifest

            local_manifest_hashes = verify_path_e_cpu_manifest(
                amendment_id=amendment_id,
                regime=regime,
                num_workers=num_workers,
                anchor_phase1b_dir=(local_anchor_dir if local_anchor_dir.is_dir() else None),
            )

    # 2. Bind deployed Spend Authority revision & current ledger state SHA-256 BEFORE live billing query
    #    (fixes S2-R20 P0-1: any intervening spend between billing snapshot and reserve/claim fails closed!).
    authority_fn = _get_deployed_spend_authority()
    verified_auth_sha, pre_auth_status = _verify_deployed_authority_revision(
        authority_fn, REPO_ROOT / "scripts" / "spend_authority.py"
    )
    pre_ledger_state_sha256 = compute_ledger_state_sha256(pre_auth_status["ledger"])
    if (
        pre_auth_status.get("ledger_state_sha256") is not None
        and pre_auth_status["ledger_state_sha256"] != pre_ledger_state_sha256
    ):
        raise RuntimeError(
            f"BILLING GUARD REFUSED: authority status ledger_state_sha256="
            f"{pre_auth_status['ledger_state_sha256']!r} != locally recomputed {pre_ledger_state_sha256!r}."
        )

    # 3. Live Modal billing summary & local pre-check using exact Decimal strings (zero float truncation!)
    from decimal import Decimal as _Decimal

    exp_timeout_s = platform_timeout_seconds_for_mode(mode)
    mode_overage_usd = HARD_MAX_AUTHORIZED_OVERAGE_USD if mode == "path_e_resume" else 0.0
    billing_pre = _query_verified_modal_billing(
        platform_timeout_s=exp_timeout_s,
        enforce_free_credit_policy=True,
        authorized_overage_usd=mode_overage_usd,
    )
    observed_rate_exact = billing_pre["rates_usd_per_hr"]["container_all_in_exact"]
    remaining_free_exact = billing_pre["remaining_free_credit_exact"]
    platform_timeout_s, eff_rate_dec, exact_quote_dec, ceil_quote_dec = compute_authoritative_exposure_exact(
        mode, observed_rate_exact
    )
    eff_rate = float(eff_rate_dec)
    projected_max_usd = float(ceil_quote_dec)
    single_cap_dec = _Decimal(str(HARD_MAX_SINGLE_RUN_USD))
    if exact_quote_dec > single_cap_dec or ceil_quote_dec > single_cap_dec:
        raise RuntimeError(
            f"BILLING GUARD REFUSED: live platform-timeout quote (exact=${exact_quote_dec}, ceil=${ceil_quote_dec}) > "
            f"single-run ceiling ${single_cap_dec} (rate=${eff_rate_dec}/hr)."
        )

    base_tag = run_tag.strip() or (
        mode if mode == "preflight" else ("path_e_pilot_v1" if mode in ("path_e_pilot", "path_e_resume") else "path_d_pilot_v1")
    )
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempt_id = f"{base_tag}_{stamp}_{secrets.token_hex(4)}"
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,96}", attempt_id):
        raise ValueError(f"Invalid attempt_id={attempt_id!r} derived from run_tag={run_tag!r}; use [A-Za-z0-9_-].")
    ticket_token = secrets.token_hex(24)

    print(
        f"[billing-guard] attempt_id={attempt_id}, eff_rate=${eff_rate:.4f}/hr, "
        f"credits_used=${billing_pre['credits_used_usd']:.2f}, "
        f"remaining_free=${billing_pre['remaining_free_credit_est_usd']:.2f}, "
        f"alloc={eff_mins}m, platform_timeout={platform_timeout_s}s -> "
        f"reserved_platform_max=${projected_max_usd:.4f} (single_cap=${HARD_MAX_SINGLE_RUN_USD:.2f}, cum_cap=${eff_bud:.2f})",
        flush=True,
    )

    #    Reserve exposure & mint single-use ticket bound to `pre_ledger_state_sha256` & pre-billing snapshot!
    account_res = authority_fn.remote(
        "reserve",
        attempt_id=attempt_id,
        mode=mode,
        max_allocation_minutes=eff_mins,
        num_workers=(num_workers if mode in ("path_d_pilot", "path_e_pilot", "path_e_resume") else 4),
        regime=regime,
        amendment_id=(amendment_id if mode in ("path_d_pilot", "path_e_pilot", "path_e_resume") else ""),
        observed_all_in_rate_usd_hr=observed_rate_exact,
        remaining_free_credit_usd=remaining_free_exact,
        caller_budget_cap_usd=eff_bud,
        ticket_token=ticket_token,
        expected_authority_code_sha256=verified_auth_sha,
        billing_pre_queried_utc=billing_pre.get("queried_started_utc", billing_pre["queried_utc"]),
        billing_pre_cycle_month=billing_pre["billing_cycle_month"],
        billing_pre_ledger_state_sha256=pre_ledger_state_sha256,
        billing_pre_raw_summary=billing_pre["raw_summary"],
        billing_pre_rates=billing_pre["raw_rates"],
    )
    _verify_deployed_authority_revision(
        authority_fn, REPO_ROOT / "scripts" / "spend_authority.py", existing_response=account_res
    )
    reservation = account_res["reservation"]
    auth_projected_max_usd = float(account_res["projected_max_usd"])

    inv_meta = {
        "attempt_id": attempt_id,
        "authority_app": AUTHORITY_APP_NAME,
        "authority_code_sha256": verified_auth_sha,
        "billing_pre_launch": billing_pre,
        "account_reservation": reservation,
        "platform_timeout_s": int(account_res["platform_timeout_s"]),
        "projected_max_usd": auth_projected_max_usd,
        "single_run_ceiling_usd": HARD_MAX_SINGLE_RUN_USD,
        "effective_budget_cap_usd": eff_bud,
        "local_manifest_hashes": local_manifest_hashes,
        "git_provenance": _local_git_provenance(),
    }

    # 4. Pre-dispatch account-wide admissibility recheck right BEFORE `.remote()` (fixes S2-R16 P0-2):
    #    If an intervening late-evidence hard HOLD or cost hike landed between `reserve` and dispatch,
    #    abort cleanly at $0 BEFORE spinning up any GPU container and revoke the now-inadmissible ticket!
    try:
        adm_resp = authority_fn.remote(
            "check_claim_admissible",
            attempt_id=attempt_id,
            mode=mode,
            max_allocation_minutes=eff_mins,
            ticket_token=ticket_token,
            expected_authority_code_sha256=verified_auth_sha,
        )
        _verify_deployed_authority_revision(
            authority_fn, REPO_ROOT / "scripts" / "spend_authority.py", existing_response=adm_resp
        )
    except Exception as adm_exc:
        try:
            authority_fn.remote(
                "reconcile",
                attempt_id=attempt_id,
                requested_status="aborted_before_dispatch",
                observed_cost_usd="0",
                note=f"pre_dispatch_admissibility_refused_before_remote: {adm_exc}",
                expected_authority_code_sha256=verified_auth_sha,
                dispatch_confirmed_not_started=True,
                billing_status="not_applicable_zero_dispatch",
            )
        except Exception:
            pass
        raise SystemExit(
            f"ADMISSION REFUSED immediately before GPU dispatch (remote never started): {adm_exc}"
        ) from adm_exc

    # 5. Persist pending local receipt BEFORE calling GPU `.remote(...)`!
    local_out = REPO_ROOT / "runs" / "modal_h100" / f"{attempt_id}_result.json"
    _atomic_write_json(
        local_out,
        {
            "attempt_id": attempt_id,
            "mode": mode,
            "status": "dispatched_pending",
            "dispatched_utc": _utc_now_iso(),
            "local_invocation_meta": inv_meta,
        },
    )

    t_client0_ns = time.monotonic_ns()
    run_started_utc = _utc_now_iso()
    res: dict = {"attempt_id": attempt_id, "mode": mode, "ok": False}
    remote_exc: BaseException | None = None
    try:
        if mode == "preflight":
            res = run_preflight_h100.remote(
                attempt_id=attempt_id,
                ticket_token=ticket_token,
                regime=regime,
                max_allocation_minutes=eff_mins,
                invocation_meta=inv_meta,
            )
        elif mode == "path_e_pilot":
            res = run_path_e_h100.remote(
                attempt_id=attempt_id,
                ticket_token=ticket_token,
                regime=regime,
                max_allocation_minutes=eff_mins,
                num_workers=num_workers,
                step_timeout_s=step_timeout_s,
                task_timeout_s=task_timeout_s,
                amendment_id=amendment_id,
                anchor_phase1b_rel=anchor_phase1b_rel,
                invocation_meta=inv_meta,
            )
        elif mode == "path_e_resume":
            res = run_path_e_resume_h100.remote(
                attempt_id=attempt_id,
                ticket_token=ticket_token,
                regime=regime,
                max_allocation_minutes=eff_mins,
                num_workers=num_workers,
                step_timeout_s=step_timeout_s,
                task_timeout_s=task_timeout_s,
                amendment_id=amendment_id,
                anchor_phase1b_rel=anchor_phase1b_rel,
                resume_cal_rel=resume_cal_rel,
                invocation_meta=inv_meta,
            )
        else:
            res = run_path_d_h100.remote(
                attempt_id=attempt_id,
                ticket_token=ticket_token,
                regime=regime,
                max_allocation_minutes=eff_mins,
                num_workers=num_workers,
                step_timeout_s=step_timeout_s,
                task_timeout_s=task_timeout_s,
                amendment_id=amendment_id,
                anchor_phase1b_rel=anchor_phase1b_rel,
                invocation_meta=inv_meta,
            )
    except BaseException as exc:
        remote_exc = exc
        res["remote_exception"] = f"{type(exc).__name__}: {exc}"
    finally:
        from fractions import Fraction as _Fraction

        client_wall_ns = max(0, time.monotonic_ns() - t_client0_ns)
        client_wall_s = client_wall_ns / 1_000_000_000.0
        run_finished_utc = _utc_now_iso()
        res["run_started_utc"] = run_started_utc
        res["run_finished_utc"] = run_finished_utc
        res["client_observed_wall_ns"] = client_wall_ns
        res["client_observed_wall_s"] = client_wall_s
        res["reconciled_utc"] = run_finished_utc
        modal_app_id = res.get("modal_app_id") or getattr(app, "app_id", None) or os.environ.get("MODAL_APP_ID")
        if modal_app_id:
            res["modal_app_id"] = modal_app_id
        client_dur_fr = _Fraction(client_wall_ns, 1_000_000_000)
        pre_commit_dur_fr = compute_exact_duration_seconds_fraction(
            duration_ns=res.get("pre_commit_container_ns"),
            duration_s=res.get("pre_commit_container_s"),
            label="pre_commit_container",
        )
        post_commit_dur_fr = compute_exact_duration_seconds_fraction(
            duration_ns=res.get("post_commit_container_ns"),
            duration_s=res.get("post_commit_container_s"),
            label="post_commit_container",
        )
        container_dur_fr = max(pre_commit_dur_fr, post_commit_dur_fr)
        eff_rate_dec = _to_exact_decimal(
            account_res.get("effective_rate_usd_hr_exact", eff_rate), "effective_rate_usd_hr_exact", strict_positive=True
        )
        auth_proj_dec = _to_exact_decimal(auth_projected_max_usd, "auth_projected_max_usd", strict_positive=True)
        # Never price pre-allocation client queue time as known GPU time on a clean owner stop;
        # use container-side duration (covering receipt, terminal marker, and volume commit) for
        # clean owner stops and fall back to client wall duration only when stop is unverified/ambiguous!
        _, container_cost_dec, _ = compute_duration_cost_exact(container_dur_fr, eff_rate_dec)
        _, fallback_cost_dec, _ = compute_duration_cost_exact(
            max(client_dur_fr, container_dur_fr),
            eff_rate_dec,
        )

        # Require owner claim + BOTH driver AND SGLang process groups verified dead + zero teardown errors!
        clean_owner_stop = (
            remote_exc is None
            and res.get("ticket_claimed_by_this_container") is True
            and res.get("driver_pg_verified_dead") is True
            and res.get("sglang_pg_verified_dead") is True
            and res.get("teardown_error") is None
        )
        if remote_exc is not None:
            requested_status = "ambiguous_remote_disconnect"
            observed_cost_dec = max(fallback_cost_dec, auth_proj_dec)
        elif not clean_owner_stop:
            requested_status = "unverified_stop"
            observed_cost_dec = max(fallback_cost_dec, auth_proj_dec)
        elif (
            res.get("ok") is True
            and res.get("driver_timed_out") is False
            and res.get("final_summary_present") is True
        ):
            requested_status = "completed_ok"
            observed_cost_dec = container_cost_dec if container_dur_fr > 0 else fallback_cost_dec
        else:
            requested_status = "failed_verified_stopped"
            observed_cost_dec = container_cost_dec if container_dur_fr > 0 else fallback_cost_dec

        billing_post_obj: dict | None = None
        billing_post_err: str | None = None
        try:
            billing_post_obj, billing_post_err = _query_post_run_modal_billing_summary_and_rates()
        except Exception as bexc:
            billing_post_err = str(bexc)
        billing_report_rows: list[dict] | None = None
        billing_report_err: str | None = None
        try:
            billing_report_rows, billing_report_err = _query_modal_billing_report(run_started_utc[:10])
        except Exception as rpt_exc:
            billing_report_err = str(rpt_exc)

        container_min_cost_dec = (
            compute_duration_cost_exact(container_dur_fr, eff_rate_dec)[1]
            if container_dur_fr > 0
            else observed_cost_dec
        )
        prior_committed_before = account_res.get("cumulative_committed_before_usd", 0.0)
        att_res_start = res.get("alloc_start_utc") if clean_owner_stop else None
        att_res_end = (res.get("terminal_utc") or res.get("pre_commit_utc")) if clean_owner_stop else None
        observed_cost_dec = apply_post_run_billing_compliance(
            res,
            billing_pre=billing_pre,
            billing_post=billing_post_obj,
            billing_error=billing_post_err,
            observed_cost=observed_cost_dec,
            auth_projected_max_usd=auth_proj_dec,
            app_id=modal_app_id,
            run_started_utc=run_started_utc,
            run_finished_utc=run_finished_utc,
            resource_window_started_utc=att_res_start,
            resource_window_finished_utc=att_res_end,
            billing_report_rows=billing_report_rows,
            billing_report_error=billing_report_err,
            container_min_cost_usd=container_min_cost_dec,
            cumulative_committed_before_usd=prior_committed_before,
            cumulative_budget_ceiling_usd=eff_bud,
            authorized_overage_usd=mode_overage_usd,
        )
        res["estimated_run_cost_exact"] = str(observed_cost_dec)
        res["estimated_run_cost_usd"] = float(_ceil_usd4(observed_cost_dec))
        res["cost_estimate_basis"] = "max_of_duration_quote_and_workspace_metered_delta_not_attempt_invoice"

        note_parts = [
            p
            for p in (
                res.get("remote_exception"),
                str(res.get("fatal_error") or res.get("teardown_error") or ""),
                (
                    f"billing_compliance={res.get('billing_compliance_status')}: {res.get('billing_compliance_reason')}"
                    if res.get("billing_compliance_passed") is not True
                    else ""
                ),
            )
            if p
        ]
        note_txt = "; ".join(note_parts)
        billing_evidence_payload = {
            "attempt_id": attempt_id,
            "app_id": modal_app_id,
            "billing_pre": billing_pre,
            "billing_post": billing_post_obj,
            "billing_error": billing_post_err,
            "billing_report_rows": billing_report_rows,
            "billing_report_error": billing_report_err,
            "run_started_utc": run_started_utc,
            "run_finished_utc": run_finished_utc,
            "resource_window_started_utc": att_res_start,
            "resource_window_finished_utc": att_res_end,
            "container_min_cost_usd": str(container_min_cost_dec),
            "post_commit_container_ns": (
                res.get("post_commit_container_ns")
                if (clean_owner_stop and type(res.get("post_commit_container_ns")) is int)
                else None
            ),
        }
        try:
            # Authority independently verifies owner Volume terminal marker, exact deployed revision,
            # AND attempt/cycle-bound post-run billing evidence before mutating or clearing any HOLD!
            auth_rec = authority_fn.remote(
                "reconcile",
                attempt_id=attempt_id,
                requested_status=requested_status,
                observed_cost_usd=str(observed_cost_dec),
                note=note_txt,
                expected_authority_code_sha256=verified_auth_sha,
                billing_status=res.get("billing_compliance_status"),
                billing_evidence=billing_evidence_payload,
            )
            _verify_deployed_authority_revision(
                authority_fn, REPO_ROOT / "scripts" / "spend_authority.py", existing_response=auth_rec
            )
            res["account_ledger_reconciliation"] = auth_rec["reconciliation"]
        except Exception as rec_exc:
            res["account_ledger_reconciliation_error"] = str(rec_exc)
        _atomic_write_json(local_out, res)
        print(f"\n=== SAVED RECONCILED LOCAL RECEIPT: {local_out} ===")

    assert_post_run_cli_success(
        res,
        mode=mode,
        requested_status=requested_status,
        remote_exc=remote_exc,
        local_out=local_out,
    )


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser(description="GateAudit local Modal pilot helper")
    _ap.add_argument("--reconcile-attempt", required=True, help="Attempt ID to reconcile against closed-hour Modal billing")
    _ns = _ap.parse_args()
    reconcile_saved_attempt(_ns.reconcile_attempt.strip())
