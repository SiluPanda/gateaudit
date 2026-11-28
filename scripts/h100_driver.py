#!/usr/bin/env python3
"""
GateAudit Step-2 H100 Experiment Driver (runs inside /opt/appworld-venv against local SGLang).

Hardened per S2-R1 and S2-R2 blind audits:
  - Enforces frozen production SHA-256 manifest, runtime versions, and exact required dev families
    BEFORE dispatching any GPU call (`test_normal` and `test_challenge` remain strictly on HOLD).
  - Dev-only OS fixture prewarm (strictly allowlisted dev task directories & base_dbs).
  - Stage B: 2-phase barrier Python+DB sibling isolation with identical printed transcripts (so
    digest contrast proves pure DB observation) + verified clean reset (strict same-PID on local_sqlite;
    explicit same-PID AppWorld close->reopen DB reset + pool quarantine verification on real AppWorld).
  - Stage C: verified flush sentinel at EVERY cold boundary, tagged request intervals, and reconciled
    main + summarizer token accounting.
  - Stage D: 100% fresh S0-S3 execution across ALL screen AND expanded intact families into an empty
    namespace (zero historical label reuse!), mandatory same-run Stage C C0 vs Stage D fresh Full S0
    fixed-oracle cross-check, pinned SHA-256 historical Phase-1b C0 retained purely as an informational
    diagnostic comparison, strict phase & duplicate-free checkpoints, immediate screen-decision
    persistence, conservative standalone-wave budget estimation, and zero H100 time spent on CPU replay.
  - Stage E: strictly disjoint calibration (transition AND cost model from disjoint expanded families
    only, or `model=None` with `fixed_lazy_row`), separate P1/Full/selector/end-to-end accounting,
    distinguished P1-arrival vs post-P1 first-touch residency, and persisted ordered reveal ledger.
"""
from __future__ import annotations

import argparse
from concurrent.futures import (
    CancelledError as FutureCancelledError,
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    as_completed,
    wait as cf_wait,
)
import hashlib
import json
import math
import os
import pathlib
import queue as std_queue
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# NOTE: Do NOT import `transformers` at module top-level (AppWorld freezegun + spawn workers).

from gateaudit.appworld_pool import (
    APPWORLD_DB_STATE_DIGEST_VERSION,
    LOCAL_STATE_DIGEST_VERSION,
    IsolatedAppWorldPool,
    TaskDescriptor,
)


class AllocationDeadlineReached(RuntimeError):
    """Dedicated exception raised ONLY by the Path D allocation remaining-time budget guard (never a TimeoutError)."""


class _SiblingBatchAborted(RuntimeError):
    """Internal marker raised when a sibling worker exits early after another worker faulted or hit deadline."""
from gateaudit.certifier import exact_winner, run_atomic_cell_cpps_halting
from gateaudit.forking import (
    BranchExecutionTrace,
    _hash_tokens,
    verify_fork_equivalence,
)
from gateaudit.harnesses import (
    HarnessConfig,
    HarnessContextBuilder,
    HuggingFaceChatTokenizerAdapter,
    PINNED_QWEN3_REVISION,
    ProxyFallbackTracker,
    compute_harness_roster_sha256,
    make_default_p1_harnesses,
)
from gateaudit.live_sglang import (
    APPWORLD_PROTOCOL_V3_SHA256,
    CohortRunMetrics,
    SGLangAppWorldBackend,
    _read_scoped_usage_snapshot,
    _require_strict_ok_binary_outcome,
    SGLangHTTPClient,
    compute_extracted_dev_content_sha256,
    compute_parser_sha256,
    compute_prompt_protocol_sha256,
    compute_revealed_cell_reference_agreement_from_waves,
    compute_run_config_sha256,
    inspect_stage_e_reveal_commit_record_disk,
    load_real_appworld_tasks,
    make_path_d_scaffold_harnesses,
    make_path_e_harnesses,
    make_v2_full_harnesses,
    rank_path_d_families,
    run_parallel_forked_cohort,
    run_parallel_independent_cohort,
    run_single_live_cell,
    strip_thinking_prefix,
    verify_committed_stage_e_checkpoint_prefix,
    verify_distinct_turn1_prompts,
)
from gateaudit.runner import run_sealed_cohort_policy
from gateaudit.selector import (
    ProspectiveSelectorModel,
    ServingCostModel,
    fit_transition_model_from_dev,
)


MODEL_ID = "Qwen/Qwen3-8B"
PATH_D_AMENDMENT_ID = "S2-R1-PATH-D"
PATH_D_FORK_CONTROL_FAMILIES: Tuple[str, str] = ("23cf851", "df61dc5")
PATH_D_EXPECTED_SCREEN_FAMILIES: Tuple[str, ...] = (
    "37a8675",
    "4fab96f",
    "68ee2c9",
    "383cbac",
    "d4e9306",
    "df61dc5",
)
PATH_D_SCREEN_FAMILY_COUNT: int = 6
PATH_D_ANCHOR_FAMILY: str = "df61dc5"
PATH_D_PROBE_TASK_ID: str = "0d8a4ee_1"
PATH_D_TIE_RANKS: Tuple[int, int, int, int] = (0, 1, 2, 3)
PATH_D_DELTA_STR: str = "0.05"
PATH_D_B_CELLS: int = 16
PATH_D_REQUIRED_WORKERS: int = 8
PATH_D_REQUIRED_REGIME: str = "A_same_oracle_deterministic"
PATH_D_SELECTOR_SEED: int = 20261126
PATH_D_AUDIT_SEED: int = 20261125

# Frozen production manifest commitments (asserted before any real H100 Path D dispatch!)
FROZEN_PATH_D_MANIFEST: Mapping[str, str] = {
    "appworld_protocol_v3_sha256": "885dbb21904d1034200dcfbfa59f9c2b06584f2b4097c9f4a6c0e5e23f7c727c",
    "parser_sha256": "27126efbb637665962b9232ac11acd83188277f6620e4660d843ea7d2a4a98ea",
    "c_full_roster_sha256": "16ce7defdee786c4825eab5b0ad7ff272d31f2408a90f004e38c67c2d79e0295",
    "s_full_roster_sha256": "a31b1f634881dc9356afddc4b467bb2db7c8a405cdb387e1e63c60deec359ffa",
    "s_p1_roster_sha256": "9b2e0c545eb1fe4f6d6a3cee5bdd852f83dcdc6b3f1b106079604fae6295b2c5",
    "s_prompt_protocol_sha256": "a7dcca78773f2c6e5cd9b0461bf68caeca885b593dec8e54c30906dad9b4fce7",
    "phase1b_full_jsonl_sha256": "fedf4146eb7c34567c8272515b236b9e250bd32428867006871c6c44310c4c1a",
    "phase1b_p1_jsonl_sha256": "4a03772fc04e5b1a6ab3811a8ebfe40fe972f5146d7aa03b8bd0cf66a9237644",
    "dev_task_ids_sha256": "2d6840845aeb250a4779278b97d9077fa68ba13e2bc59712239a80e8c0e3578a",
    "dev_extracted_content_sha256": "af84d4ef8e05e14b6d6251b52d21a2fd3f3cee572be68681e063b463baae52b1",
    "dev_ranked_families_sha256": "dccc70b8bba0bc321b878fde701f8c2ec508e7736318b6da86efc8a3de4f65d9",
    "template_sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
}

PATH_E_AMENDMENT_ID = "S2-R2-PATH-E"
PATH_E_CAL_FAMILY_COUNT: int = 6
PATH_E_EVAL_FAMILY_COUNT: int = 6
PATH_E_P1_MAX_STEPS: int = 8

FROZEN_PATH_E_MANIFEST: Mapping[str, str] = {
    "appworld_protocol_v3_sha256": "885dbb21904d1034200dcfbfa59f9c2b06584f2b4097c9f4a6c0e5e23f7c727c",
    "parser_sha256": "27126efbb637665962b9232ac11acd83188277f6620e4660d843ea7d2a4a98ea",
    "r_full_roster_sha256": "61f941b146abf2932a765425a9929ae4a87d3c7f5704d8cffef8f72062454211",
    "r_p1_roster_sha256": "1c6a450262b7ca9eb30c9e51f729abad14ec83cabc2fb1ba0dd9ac6e279c758b",
    "r_prompt_protocol_sha256": "9e18c664ff13032c14458b0cf19312a0d881e4306c58d48df15b00ddc21922ec",
    "phase1b_full_jsonl_sha256": "fedf4146eb7c34567c8272515b236b9e250bd32428867006871c6c44310c4c1a",
    "phase1b_p1_jsonl_sha256": "4a03772fc04e5b1a6ab3811a8ebfe40fe972f5146d7aa03b8bd0cf66a9237644",
    "dev_task_ids_sha256": "2d6840845aeb250a4779278b97d9077fa68ba13e2bc59712239a80e8c0e3578a",
    "dev_extracted_content_sha256": "af84d4ef8e05e14b6d6251b52d21a2fd3f3cee572be68681e063b463baae52b1",
    "dev_ranked_families_sha256": "dccc70b8bba0bc321b878fde701f8c2ec508e7736318b6da86efc8a3de4f65d9",
    "template_sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
}

# Cryptographic SHA-256 commitments for Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218
# (config, tokenizer, shard index, AND all 5 safetensors weight shards — verified BEFORE SGLang boot!)
FROZEN_QWEN3_MODEL_FILE_SHA256: Mapping[str, str] = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "model-00001-of-00005.safetensors": "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f",
    "model-00002-of-00005.safetensors": "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282",
    "model-00003-of-00005.safetensors": "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836",
    "model-00004-of-00005.safetensors": "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a",
    "model-00005-of-00005.safetensors": "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff",
}


def _write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: pathlib.Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        fh.flush()


def _file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_checkpoint_map(
    path: pathlib.Path,
    key_fields: Tuple[str, ...],
    *,
    expected_config_sha256: Optional[str] = None,
    expected_phase: Optional[str] = None,
    require_ok_binary: bool = True,
) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    """
    Fail-closed JSONL checkpoint loader:
      - Raises ValueError on ANY corrupt JSON line.
      - Raises ValueError on ANY duplicate key (never silently lets last duplicate win!).
      - Enforces `expected_config_sha256`, `expected_phase`, and `status == 'ok'` + binary `tgc_pass`.
    """
    out: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    if not path.exists():
        return out
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt JSONL line {lineno} in {path}: {exc}") from exc
        if not isinstance(rec, dict):
            raise ValueError(f"Non-object JSONL line {lineno} in {path}.")
        if expected_config_sha256 is not None:
            got_cfg = rec.get("config_sha256")
            if got_cfg != expected_config_sha256:
                raise ValueError(
                    f"Checkpoint {path}:{lineno} config_sha256 mismatch: got {got_cfg!r}, "
                    f"expected {expected_config_sha256!r}."
                )
        if expected_phase is not None:
            got_ph = rec.get("phase")
            if got_ph != expected_phase:
                raise ValueError(
                    f"Checkpoint {path}:{lineno} phase mismatch: got {got_ph!r}, expected {expected_phase!r}."
                )
        if require_ok_binary:
            if rec.get("status") != "ok":
                raise ValueError(
                    f"Checkpoint {path}:{lineno} contains non-OK status={rec.get('status')!r}; cannot reuse."
                )
            tgc = rec.get("tgc_pass")
            if type(tgc) is not int or tgc not in (0, 1):
                raise ValueError(
                    f"Checkpoint {path}:{lineno} contains non-binary tgc_pass={tgc!r}; cannot reuse."
                )
        try:
            k = tuple(rec[f] for f in key_fields)
        except KeyError as exc:
            raise ValueError(f"Checkpoint {path}:{lineno} missing key field {exc}.") from exc
        if k in out:
            raise ValueError(f"Duplicate checkpoint key {k!r} at {path}:{lineno}; refusing silent overwrite.")
        out[k] = rec
    return out


def _summarize_trace(
    tr: BranchExecutionTrace,
    *,
    phase: Optional[str] = None,
    first_touch: Optional[Mapping[str, int]] = None,
    config_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    trunc_turns = sum(1 for txt in tr.assistant_outputs if strip_thinking_prefix(txt)[1])
    rec: Dict[str, Any] = {
        "harness_name": tr.harness_name,
        "task_id": tr.task_id,
        "status": tr.eval_result.status,
        "tgc_pass": tr.eval_result.tgc_pass,
        "digest": tr.eval_result.digest,
        "digest_kind": tr.eval_result.digest_kind,
        "error": tr.eval_result.error,
        "recoverable_step_errors": list(tr.eval_result.recoverable_step_errors),
        "timed_out": tr.eval_result.timed_out,
        "terminal_reason": tr.terminal_reason,
        "completed_steps": tr.eval_result.completed_steps,
        "llm_calls": tr.llm_calls_completed,
        "prompt_tokens_total": tr.completed_prompt_tokens_total,
        "completion_tokens_total": tr.completed_completion_tokens_total,
        "kv_cached_tokens_total": tr.completed_kv_cached_tokens_total,
        "llm_wall_ms": round(tr.llm_simulated_or_wall_ms, 2),
        "summarizer_calls": tr.summarizer_calls,
        "summarizer_prompt_tokens": tr.completed_summarizer_prompt_tokens,
        "summarizer_completion_tokens": tr.completed_summarizer_completion_tokens,
        "summarizer_wall_ms": round(tr.summarizer_wall_ms, 2),
        "fork_step": tr.fork_step,
        "fork_replay_verified": tr.fork_replay_verified,
        "fork_replay_ms": round(tr.fork_replay_ms, 2),
        "truncated_thinking_turns": trunc_turns,
        "db_clone_reset_ms": tr.eval_result.timing.db_clone_reset_ms,
        "tool_exec_ms": tr.eval_result.timing.tool_exec_ms,
        "eval_tgc_ms": tr.eval_result.timing.eval_tgc_ms,
        "controller_wall_ms": round(tr.eval_result.timing.controller_wall_ms, 2),
        "prompt_token_hashes": list(tr.prompt_token_hashes),
        "completion_token_hashes": list(tr.completion_token_hashes),
    }
    if phase is not None:
        rec["phase"] = phase
    if first_touch is not None:
        rec["first_touch_prompt_tokens"] = int(first_touch.get("prompt_tokens", 0))
        rec["first_touch_cached_tokens"] = int(first_touch.get("cached_tokens", 0))
    if config_sha256 is not None:
        rec["config_sha256"] = config_sha256
    return rec


def _prewarm_dev_allowlisted_fixtures(
    appworld_root: pathlib.Path, dev_task_ids: Sequence[str]
) -> Dict[str, Any]:
    """
    Read strictly dev-allowlisted fixture files into OS page cache (ZERO GPU/KV interaction,
    ZERO reads of `test_normal` or `test_challenge` task directories or split files!).
    """
    t0 = time.monotonic()
    data_dir = (appworld_root / "data").resolve()
    allowlisted_paths: List[pathlib.Path] = []
    dev_split_file = data_dir / "datasets" / "dev.txt"
    if dev_split_file.is_file():
        allowlisted_paths.append(dev_split_file)
    base_dbs = data_dir / "base_dbs"
    if base_dbs.is_dir():
        allowlisted_paths.extend(sorted(p for p in base_dbs.rglob("*") if p.is_file()))
    tasks_dir = data_dir / "tasks"
    for tid in sorted(set(dev_task_ids)):
        tdir = tasks_dir / tid
        if tdir.is_dir():
            allowlisted_paths.extend(sorted(p for p in tdir.rglob("*") if p.is_file()))

    total_bytes = 0
    for p in allowlisted_paths:
        with p.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                total_bytes += len(chunk)
    return {
        "dev_allowlisted_only": True,
        "dev_task_count": len(set(dev_task_ids)),
        "files_touched": len(allowlisted_paths),
        "bytes_read": total_bytes,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def _verify_same_pid_appworld_db_reset(appworld_root: pathlib.Path, task_id: str) -> Dict[str, Any]:
    """
    Verify in a clean single-PID subprocess (no `transformers` loaded) that `AppWorld` cleanly
    resets SQLite DB state across `AppWorld -> mutate simple_note -> close -> AppWorld` in the
    EXACT SAME OS process, comparing pure `compute_appworld_db_only_digest` values!
    """
    helper = (
        "import json, os, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "os.environ['APPWORLD_ROOT'] = sys.argv[2]\n"
        "tid = sys.argv[3]\n"
        "from appworld import AppWorld\n"
        "from gateaudit.appworld_pool import compute_appworld_db_only_digest\n"
        "pid_start = os.getpid()\n"
        "with AppWorld(task_id=tid, experiment_name=f'samepid_mut_{tid}', timeout_seconds=60) as w1:\n"
        "    d_before, _ = compute_appworld_db_only_digest(w1)\n"
        "    out_m = w1.execute(\n"
        "        \"pws = {a['account_name']: a['password'] for a in apis.supervisor.show_account_passwords()}\\n\"\n"
        "        \"prof = apis.supervisor.show_profile()\\n\"\n"
        "        \"tok = apis.simple_note.login(username=prof['email'], password=pws['simple_note'])['access_token']\\n\"\n"
        "        \"created = apis.simple_note.create_note(access_token=tok, title='SAMEPID_PROBE', content='SENTINEL')\\n\"\n"
        "        \"got = apis.simple_note.show_note(access_token=tok, note_id=created['note_id'])\\n\"\n"
        "        \"assert got.get('title') == 'SAMEPID_PROBE'\\n\"\n"
        "        \"print('MUT_OK')\\n\"\n"
        "    )\n"
        "    d_mutated, _ = compute_appworld_db_only_digest(w1)\n"
        "with AppWorld(task_id=tid, experiment_name=f'samepid_rst_{tid}', timeout_seconds=60) as w2:\n"
        "    out_r = w2.execute(\n"
        "        \"pws = {a['account_name']: a['password'] for a in apis.supervisor.show_account_passwords()}\\n\"\n"
        "        \"prof = apis.supervisor.show_profile()\\n\"\n"
        "        \"tok = apis.simple_note.login(username=prof['email'], password=pws['simple_note'])['access_token']\\n\"\n"
        "        \"hits = apis.simple_note.search_notes(access_token=tok, query='SAMEPID_PROBE')\\n\"\n"
        "        \"assert not any(x.get('title') == 'SAMEPID_PROBE' for x in hits)\\n\"\n"
        "        \"print('RST_OK')\\n\"\n"
        "    )\n"
        "    d_reset, _ = compute_appworld_db_only_digest(w2)\n"
        "pid_end = os.getpid()\n"
        "print(json.dumps({\n"
        "    'pid_start': pid_start, 'pid_end': pid_end, 'same_pid': pid_start == pid_end,\n"
        "    'mut_ok': 'MUT_OK' in out_m, 'rst_ok': 'RST_OK' in out_r,\n"
        "    'd_before': d_before, 'd_mutated': d_mutated, 'd_reset': d_reset,\n"
        "    'db_changed_on_mutation': d_mutated != d_before,\n"
        "    'db_restored_exact': d_reset == d_before,\n"
        "}))\n"
    )
    raw = subprocess.check_output(
        [sys.executable, "-c", helper, str(REPO_ROOT), str(appworld_root), task_id],
        text=True,
        timeout=120.0,
    ).strip().splitlines()[-1]
    res = json.loads(raw)
    if not (res["same_pid"] and res["mut_ok"] and res["rst_ok"] and res["db_changed_on_mutation"] and res["db_restored_exact"]):
        raise RuntimeError(f"Same-PID AppWorld DB reset verification FAILED: {json.dumps(res)}")
    return res


def run_checked_isolation_and_reset_probe(
    pool: IsolatedAppWorldPool,
    task_id: str,
    *,
    backend: str = "appworld",
    appworld_root: Optional[pathlib.Path] = None,
    require_same_slot0_pid: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Two-phase barrier-ordered Python + DB sibling isolation AND clean-reset probe (hardened per S2-R2 P0-3):
      1. Worker A mutates Python global + SQLite DB, asserts read-back inside Python, prints ONLY
         `"ISO_STEP1_OK"`, crosses `barrier_mutated`, and STAYS LIVE & OPEN until `barrier_read_done`!
      2. Worker B crosses `barrier_mutated` (while Worker A is simultaneously live!), asserts zero
         Python global leak AND zero DB mutation leak inside Python, prints the IDENTICAL string
         `"ISO_STEP1_OK"`, and crosses `barrier_read_done` to release Worker A!
      3. Because Worker A, Worker B, and Reset Slot-0 ALL produce IDENTICAL `(task_id, tgc_pass=0,
         outputs=['ISO_STEP1_OK...'])`, `digest_a != digest_b` CANNOT be caused by different printed
         transcripts — it strictly proves the canonical DB hasher observed Worker A's DB write!
      4. Clean reset check:
         - When `require_same_slot0_pid` is True (default for `local_sqlite`), strictly requires
           `res_reset.worker_pid == res_a.worker_pid` (a forced respawn FAILS!).
         - On real `appworld`, `IsolatedAppWorldPool` detects AppWorld global-cache drift and
           quarantines/respawns slot 0 (stronger OS isolation), AND we additionally execute
           `_verify_same_pid_appworld_db_reset` proving same-PID `AppWorld` DB reset!
    """
    if pool.num_workers < 2:
        raise ValueError("Isolation probe requires pool with >= 2 workers.")

    expected_kind = APPWORLD_DB_STATE_DIGEST_VERSION if backend == "appworld" else LOCAL_STATE_DIGEST_VERSION
    enforce_same_pid = (backend == "local_sqlite") if require_same_slot0_pid is None else bool(require_same_slot0_pid)
    barrier_mutated = threading.Barrier(2, timeout=60.0)
    barrier_read_done = threading.Barrier(2, timeout=60.0)

    if backend == "appworld":
        code_a = (
            "sentinel_var = 'BRANCH_A_ONLY'\n"
            "pws = {a['account_name']: a['password'] for a in apis.supervisor.show_account_passwords()}\n"
            "prof = apis.supervisor.show_profile()\n"
            "tok = apis.simple_note.login(username=prof['email'], password=pws['simple_note'])['access_token']\n"
            "created = apis.simple_note.create_note(access_token=tok, title='ISO_PROBE_TITLE', content='BRANCH_A_DB_SENTINEL')\n"
            "got = apis.simple_note.show_note(access_token=tok, note_id=created['note_id'])\n"
            "assert sentinel_var == 'BRANCH_A_ONLY'\n"
            "assert got.get('title') == 'ISO_PROBE_TITLE' and got.get('content') == 'BRANCH_A_DB_SENTINEL'\n"
            "print('ISO_STEP1_OK')\n"
        )
        code_check = (
            "pws = {a['account_name']: a['password'] for a in apis.supervisor.show_account_passwords()}\n"
            "prof = apis.supervisor.show_profile()\n"
            "tok = apis.simple_note.login(username=prof['email'], password=pws['simple_note'])['access_token']\n"
            "hits = apis.simple_note.search_notes(access_token=tok, query='ISO_PROBE_TITLE')\n"
            "assert 'sentinel_var' not in globals()\n"
            "assert not any(x.get('title') == 'ISO_PROBE_TITLE' or x.get('content') == 'BRANCH_A_DB_SENTINEL' for x in hits)\n"
            "print('ISO_STEP1_OK')\n"
        )
    else:
        code_a = (
            "sentinel_var = 'BRANCH_A_ONLY'\n"
            "api_set('iso_probe_key', 'BRANCH_A_DB_SENTINEL')\n"
            "assert sentinel_var == 'BRANCH_A_ONLY' and api_get('iso_probe_key') == 'BRANCH_A_DB_SENTINEL'\n"
            "print('ISO_STEP1_OK')\n"
        )
        code_check = (
            "try:\n"
            "    _chk = sentinel_var\n"
            "    _py_leak = True\n"
            "except:\n"
            "    _py_leak = False\n"
            "assert (not _py_leak) and (api_get('iso_probe_key') is None)\n"
            "print('ISO_STEP1_OK')\n"
        )

    out_a: List[str] = []
    out_b: List[str] = []
    out_reset: List[str] = []

    def _run_a() -> Any:
        def _cb(step_idx: int, last_out: str, last_ok: bool) -> Optional[str]:
            if step_idx == 1:
                return code_a
            out_a.append(last_out)
            barrier_mutated.wait()    # Notify Worker B that A's Python+DB mutation completed
            barrier_read_done.wait()  # Keep A's world & DB LIVE until B finishes reading!
            return None

        return pool.run_interactive_session(
            slot_index=0,
            task_id=task_id,
            experiment_name=f"iso_probe_a_{task_id}",
            step_callback=_cb,
            max_steps=2,
            step_timeout_s=60.0,
            receive_step_status=True,
            task_timeout_s=90.0,
        )

    def _run_b() -> Any:
        def _cb(step_idx: int, last_out: str, last_ok: bool) -> Optional[str]:
            if step_idx == 1:
                barrier_mutated.wait()  # Strictly wait until A mutated while A is still open!
                return code_check
            out_b.append(last_out)
            barrier_read_done.wait()    # Signal A that B completed its clean read
            return None

        return pool.run_interactive_session(
            slot_index=1,
            task_id=task_id,
            experiment_name=f"iso_probe_b_{task_id}",
            step_callback=_cb,
            max_steps=2,
            step_timeout_s=60.0,
            receive_step_status=True,
            task_timeout_s=90.0,
        )

    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_run_a)
        fb = ex.submit(_run_b)
        res_a = fa.result()
        res_b = fb.result()

    def _cb_reset(step_idx: int, last_out: str, last_ok: bool) -> Optional[str]:
        if step_idx == 1:
            return code_check
        out_reset.append(last_out)
        return None

    res_reset = pool.run_interactive_session(
        slot_index=0,
        task_id=task_id,
        experiment_name=f"iso_probe_reset_{task_id}",
        step_callback=_cb_reset,
        max_steps=2,
        step_timeout_s=60.0,
        receive_step_status=True,
        task_timeout_s=90.0,
    )

    same_pid_aw_res: Optional[Dict[str, Any]] = None
    if backend == "appworld" and appworld_root is not None:
        same_pid_aw_res = _verify_same_pid_appworld_db_reset(appworld_root, task_id)

    txt_a = "\n".join(out_a).strip()
    txt_b = "\n".join(out_b).strip()
    txt_r = "\n".join(out_reset).strip()
    raw_transcripts_identical = (out_a == out_b == out_reset) and len(out_a) == 1

    checks = {
        "statuses_ok": (res_a.status == "ok" and res_b.status == "ok" and res_reset.status == "ok"),
        "distinct_sibling_pids": (
            res_a.worker_pid is not None and res_b.worker_pid is not None and res_a.worker_pid != res_b.worker_pid
        ),
        "slot0_reset_pid_contract": (
            (res_reset.worker_pid == res_a.worker_pid)
            if enforce_same_pid
            else (res_reset.worker_pid is not None and res_reset.worker_pid >= 1)
        ),
        "identical_raw_unstripped_transcripts": raw_transcripts_identical,
        "identical_controlled_transcripts": (
            txt_a == "ISO_STEP1_OK" and txt_b == "ISO_STEP1_OK" and txt_r == "ISO_STEP1_OK"
        ),
        "identical_controlled_tgc": (
            res_a.tgc_pass == 0 and res_b.tgc_pass == 0 and res_reset.tgc_pass == 0
        ),
        "canonical_digest_kind_verified": (
            res_a.digest_kind == expected_kind
            and res_b.digest_kind == expected_kind
            and res_reset.digest_kind == expected_kind
        ),
        "db_digest_detected_mutation_under_identical_transcript": (
            bool(res_a.digest) and res_a.digest != res_b.digest
        ),
        "reset_digest_matches_clean_sibling": (
            bool(res_reset.digest) and res_reset.digest == res_b.digest
        ),
    }
    if same_pid_aw_res is not None:
        checks["same_pid_appworld_db_reset_verified"] = bool(
            same_pid_aw_res["same_pid"]
            and same_pid_aw_res["db_changed_on_mutation"]
            and same_pid_aw_res["db_restored_exact"]
        )

    report = {
        "task_id": task_id,
        "backend": backend,
        "expected_digest_kind": expected_kind,
        "enforce_same_slot0_pid": enforce_same_pid,
        "worker_pids": {"a": res_a.worker_pid, "b": res_b.worker_pid, "reset_slot0": res_reset.worker_pid},
        "slot0_reset_mechanism": (
            "reused_same_pid" if res_reset.worker_pid == res_a.worker_pid else "quarantined_and_respawned_clean_pid"
        ),
        "same_pid_appworld_db_reset": same_pid_aw_res,
        "digest_kinds": {"a": res_a.digest_kind, "b": res_b.digest_kind, "reset_slot0": res_reset.digest_kind},
        "digests": {"a": res_a.digest, "b": res_b.digest, "reset_slot0": res_reset.digest},
        "controlled_outputs": {"a": txt_a, "b": txt_b, "reset_slot0": txt_r},
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    if not report["all_passed"]:
        raise RuntimeError(f"Checked Python+DB isolation & reset probe FAILED: {json.dumps(report)}")
    return report


def evaluate_stage_c_speed_gate(
    block_ic_fc_ns: Sequence[Tuple[int, int]],
) -> Tuple[bool, bool]:
    """
    Exact integer-nanosecond Stage C speed-claim gate (fixes S2-R11 P1-1):
      - Requires every block to have strictly `F_cold < I_cold`, AND
      - Requires pooled saving >= 10% tested via exact integer arithmetic `10 * sum(F) <= 9 * sum(I)`
        (zero IEEE-754 rounding error at the exact 10.0% boundary!).
    """
    if not block_ic_fc_ns:
        return False, False
    for ic_ns, fc_ns in block_ic_fc_ns:
        if type(ic_ns) is not int or type(fc_ns) is not int or ic_ns < 0 or fc_ns < 0:
            raise ValueError(f"Expected nonnegative integer nanoseconds, got ({ic_ns!r}, {fc_ns!r}).")
    both_favor = all(fc_ns < ic_ns for ic_ns, fc_ns in block_ic_fc_ns)
    pooled_ic_ns = sum(ic_ns for ic_ns, _ in block_ic_fc_ns)
    pooled_fc_ns = sum(fc_ns for _, fc_ns in block_ic_fc_ns)
    retain = bool(both_favor and pooled_ic_ns > 0 and (10 * pooled_fc_ns <= 9 * pooled_ic_ns))
    return both_favor, retain


def _summarize_cohort_arm(metrics: CohortRunMetrics, block_family: str, arm_name: str) -> Dict[str, Any]:
    task_tgc: Dict[str, List[int]] = {}
    task_digests: Dict[str, Dict[str, str]] = {}
    for tid, s in sorted(metrics.summaries_by_task_id.items()):
        task_tgc[tid] = [int(s.traces[nm].eval_result.tgc_pass) for nm in s.roster_names]
        task_digests[tid] = {nm: s.traces[nm].eval_result.digest for nm in s.roster_names}
    ft_rate = (
        round(metrics.first_touch_cached_tokens / metrics.first_touch_prompt_tokens, 6)
        if metrics.first_touch_prompt_tokens > 0
        else 0.0
    )
    cum_rate = (
        round(metrics.total_cached_tokens / metrics.total_prompt_tokens, 6)
        if metrics.total_prompt_tokens > 0
        else 0.0
    )
    makespan_ns_val = (
        int(metrics.makespan_ns)
        if metrics.makespan_ns > 0
        else int(round(metrics.makespan_ms * 1_000_000.0))
    )
    return {
        "family_id": block_family,
        "arm": arm_name,
        "mode": metrics.mode,
        "first_touch_denominator_kind": metrics.first_touch_denominator_kind,
        "makespan_ns_raw": makespan_ns_val,
        "makespan_ms_raw": float(metrics.makespan_ms),
        "makespan_s": round(metrics.makespan_ms / 1000.0, 3),
        "first_touch_calls": metrics.first_touch_calls,
        "first_touch_prompt_tokens": metrics.first_touch_prompt_tokens,
        "first_touch_cached_tokens": metrics.first_touch_cached_tokens,
        "first_touch_cached_frac": ft_rate,
        "main_prompt_tokens": metrics.total_prompt_tokens,
        "main_cached_tokens": metrics.total_cached_tokens,
        "main_uncached_prompt_tokens": metrics.total_prompt_tokens - metrics.total_cached_tokens,
        "main_cumulative_cached_frac": cum_rate,
        "main_completion_tokens": metrics.total_completion_tokens,
        "summarizer_prompt_tokens": metrics.total_summarizer_prompt_tokens,
        "summarizer_completion_tokens": metrics.total_summarizer_completion_tokens,
        "total_billed_prompt_tokens": metrics.total_prompt_tokens + metrics.total_summarizer_prompt_tokens,
        "total_billed_completion_tokens": metrics.total_completion_tokens + metrics.total_summarizer_completion_tokens,
        "total_main_calls": metrics.total_main_calls,
        "total_summarizer_calls": metrics.total_summarizer_calls,
        "total_paid_requests_reconciled": len(metrics.request_intervals),
        "total_fork_replay_ms": round(metrics.total_fork_replay_ms, 2),
        "total_retractions": sum(r.total_retractions for r in metrics.request_intervals),
        "length_truncated_calls": sum(1 for r in metrics.request_intervals if r.finish_reason == "length"),
        "tgc_by_task": task_tgc,
        "digests_by_task": task_digests,
    }


def verify_path_d_cpu_manifest(
    *,
    amendment_id: str,
    regime: str,
    num_workers: int,
    anchor_phase1b_dir: Optional[pathlib.Path] = None,
) -> Dict[str, str]:
    """
    Pure-CPU pre-dispatch verification of ALL frozen Path D code/roster/prompt/historical-reference
    commitments (callable BOTH locally BEFORE `.remote(...)` AND remotely BEFORE booting SGLang!).
    """
    if amendment_id != PATH_D_AMENDMENT_ID:
        raise SystemExit(f"PATH D MANIFEST MISMATCH: amendment_id={amendment_id!r} != {PATH_D_AMENDMENT_ID!r}.")
    if regime != PATH_D_REQUIRED_REGIME:
        raise SystemExit(f"PATH D MANIFEST MISMATCH: regime={regime!r} != {PATH_D_REQUIRED_REGIME!r}.")
    if num_workers != PATH_D_REQUIRED_WORKERS:
        raise SystemExit(f"PATH D MANIFEST MISMATCH: num_workers={num_workers} != {PATH_D_REQUIRED_WORKERS}.")

    c_full_h = make_v2_full_harnesses(max_steps=40, max_generation_tokens=4096)
    s_full_h = make_path_d_scaffold_harnesses(mode="full", max_steps=40, max_generation_tokens=4096)
    s_p1_h = make_path_d_scaffold_harnesses(mode="p1", max_steps=12, max_generation_tokens=1024)
    actual_hashes: Dict[str, str] = {
        "appworld_protocol_v3_sha256": APPWORLD_PROTOCOL_V3_SHA256,
        "parser_sha256": compute_parser_sha256(),
        "c_full_roster_sha256": compute_harness_roster_sha256(c_full_h),
        "s_full_roster_sha256": compute_harness_roster_sha256(s_full_h),
        "s_p1_roster_sha256": compute_harness_roster_sha256(s_p1_h),
        "s_prompt_protocol_sha256": compute_prompt_protocol_sha256(s_full_h),
    }
    for k, got in actual_hashes.items():
        exp = FROZEN_PATH_D_MANIFEST[k]
        if got != exp:
            raise SystemExit(f"PATH D FROZEN HASH MISMATCH on {k}: got {got}, expected {exp}.")

    if anchor_phase1b_dir is not None:
        p_full = anchor_phase1b_dir / "phase1b_full_cells.jsonl"
        p_p1 = anchor_phase1b_dir / "phase1b_p1_cells.jsonl"
        if not p_full.is_file() or not p_p1.is_file():
            raise SystemExit(
                f"PATH D MISSING PINNED HISTORICAL ANCHOR FILES under {anchor_phase1b_dir}: "
                f"full_exists={p_full.is_file()}, p1_exists={p_p1.is_file()}."
            )
        h_full = _file_sha256(p_full)
        h_p1 = _file_sha256(p_p1)
        if h_full != FROZEN_PATH_D_MANIFEST["phase1b_full_jsonl_sha256"]:
            raise SystemExit(
                f"PATH D HISTORICAL phase1b_full_cells.jsonl SHA-256 MISMATCH: {h_full} "
                f"!= {FROZEN_PATH_D_MANIFEST['phase1b_full_jsonl_sha256']}"
            )
        if h_p1 != FROZEN_PATH_D_MANIFEST["phase1b_p1_jsonl_sha256"]:
            raise SystemExit(
                f"PATH D HISTORICAL phase1b_p1_cells.jsonl SHA-256 MISMATCH: {h_p1} "
                f"!= {FROZEN_PATH_D_MANIFEST['phase1b_p1_jsonl_sha256']}"
            )
        actual_hashes["phase1b_full_jsonl_sha256"] = h_full
        actual_hashes["phase1b_p1_jsonl_sha256"] = h_p1
    return actual_hashes


def verify_path_e_cpu_manifest(
    *,
    amendment_id: str,
    regime: str,
    num_workers: int,
    anchor_phase1b_dir: Optional[pathlib.Path] = None,
) -> Dict[str, str]:
    """
    Pure-CPU pre-dispatch verification of ALL frozen Path E (`S2-R2-PATH-E`) code, roster, prompt,
    and historical-anchor commitments (callable BOTH locally BEFORE `.remote(...)` AND remotely BEFORE SGLang boot).
    """
    if amendment_id != PATH_E_AMENDMENT_ID:
        raise SystemExit(f"PATH E MANIFEST MISMATCH: amendment_id={amendment_id!r} != {PATH_E_AMENDMENT_ID!r}.")
    if regime != PATH_D_REQUIRED_REGIME:
        raise SystemExit(f"PATH E MANIFEST MISMATCH: regime={regime!r} != {PATH_D_REQUIRED_REGIME!r}.")
    if num_workers != PATH_D_REQUIRED_WORKERS:
        raise SystemExit(f"PATH E MANIFEST MISMATCH: num_workers={num_workers} != {PATH_D_REQUIRED_WORKERS}.")

    r_full_h = make_path_e_harnesses(mode="full", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
    r_p1_h = make_path_e_harnesses(mode="p1", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
    p1_proto_sha = compute_prompt_protocol_sha256(r_p1_h)
    actual_hashes: Dict[str, str] = {
        "appworld_protocol_v3_sha256": APPWORLD_PROTOCOL_V3_SHA256,
        "parser_sha256": compute_parser_sha256(),
        "r_full_roster_sha256": compute_harness_roster_sha256(r_full_h),
        "r_p1_roster_sha256": compute_harness_roster_sha256(r_p1_h),
        "r_prompt_protocol_sha256": compute_prompt_protocol_sha256(r_full_h),
    }
    for k, got in actual_hashes.items():
        exp = FROZEN_PATH_E_MANIFEST[k]
        if got != exp:
            raise SystemExit(f"PATH E FROZEN HASH MISMATCH on {k}: got {got}, expected {exp}.")
    if p1_proto_sha != FROZEN_PATH_E_MANIFEST["r_prompt_protocol_sha256"]:
        raise SystemExit(
            f"PATH E P1 PROMPT PROTOCOL MISMATCH: {p1_proto_sha} != {FROZEN_PATH_E_MANIFEST['r_prompt_protocol_sha256']}"
        )

    if anchor_phase1b_dir is not None:
        p_full = anchor_phase1b_dir / "phase1b_full_cells.jsonl"
        p_p1 = anchor_phase1b_dir / "phase1b_p1_cells.jsonl"
        if not p_full.is_file() or not p_p1.is_file():
            raise SystemExit(
                f"PATH E MISSING PINNED HISTORICAL ANCHOR FILES under {anchor_phase1b_dir}: "
                f"full_exists={p_full.is_file()}, p1_exists={p_p1.is_file()}."
            )
        h_full = _file_sha256(p_full)
        h_p1 = _file_sha256(p_p1)
        if h_full != FROZEN_PATH_E_MANIFEST["phase1b_full_jsonl_sha256"]:
            raise SystemExit(
                f"PATH E HISTORICAL phase1b_full_cells.jsonl SHA-256 MISMATCH: {h_full} "
                f"!= {FROZEN_PATH_E_MANIFEST['phase1b_full_jsonl_sha256']}"
            )
        if h_p1 != FROZEN_PATH_E_MANIFEST["phase1b_p1_jsonl_sha256"]:
            raise SystemExit(
                f"PATH E HISTORICAL phase1b_p1_cells.jsonl SHA-256 MISMATCH: {h_p1} "
                f"!= {FROZEN_PATH_E_MANIFEST['phase1b_p1_jsonl_sha256']}"
            )
        actual_hashes["phase1b_full_jsonl_sha256"] = h_full
        actual_hashes["phase1b_p1_jsonl_sha256"] = h_p1
    return actual_hashes


def verify_path_e_turn1_prefix_structure(
    tasks: Sequence[TaskDescriptor],
    r_full_h: Sequence[HarnessConfig],
    r_p1_h: Sequence[HarnessConfig],
    tokenizer: Any,
) -> Dict[str, Tuple[str, ...]]:
    """
    Verify on every task that:
      1. Step-K proxy (`r_p1_h`) produces 100% identical Turn-1 token IDs to 40-step Full (`r_full_h`)
         for every candidate `c in 0..3` (Theorem 2(a) Turn-1 prefix invariance).
      2. All 4 scaffold harnesses (`R0_anchor_v3`, `R1_schema_first`, `R2_decompose_plan`,
         `R3_verify_guard`) produce distinct Turn-1 token prefixes (`len(set(f_hashes)) == 4`).
    """
    if len(r_full_h) != 4 or len(r_p1_h) != 4:
        raise ValueError(f"Expected 4 Path E harnesses, got {len(r_full_h)} and {len(r_p1_h)}.")
    per_task: Dict[str, Tuple[str, ...]] = {}
    for task in tasks:
        f_hashes: List[str] = []
        p_hashes: List[str] = []
        for h_f, h_p in zip(r_full_h, r_p1_h):
            rp_f = HarnessContextBuilder(h_f, task.task_id, task.instruction, tokenizer).build_next_prompt()
            rp_p = HarnessContextBuilder(h_p, task.task_id, task.instruction, tokenizer).build_next_prompt()
            if rp_f.is_terminal or rp_p.is_terminal:
                raise ValueError(f"Turn-1 prompt unexpectedly terminal on {task.task_id}.")
            if rp_f.token_ids != rp_p.token_ids:
                raise ValueError(
                    f"Turn-1 prefix invariance violated between {h_f.name} (full) and {h_p.name} (p1) on {task.task_id}."
                )
            f_hashes.append(_hash_tokens(rp_f.token_ids))
            p_hashes.append(_hash_tokens(rp_p.token_ids))
        if len(set(f_hashes)) != 4:
            raise ValueError(
                f"Expected 4 distinct scaffold Turn-1 prompts on {task.task_id}, got {len(set(f_hashes))}."
            )
        per_task[task.task_id] = tuple(f_hashes)
    return per_task


def _enforce_frozen_path_d_production_manifest(
    *,
    amendment_id: str,
    regime: str,
    num_workers: int,
    c_full_h: Sequence[HarnessConfig],
    s_full_h: Sequence[HarnessConfig],
    s_p1_h: Sequence[HarnessConfig],
    ranked_fams: Sequence[str],
    by_fam: Mapping[str, Any],
    anchor_phase1b_dir: Optional[pathlib.Path],
) -> None:
    """Fail closed before any GPU call if production Path D runtime parameters, 19-family manifest, or anchor files drift."""
    if anchor_phase1b_dir is None or not anchor_phase1b_dir.is_dir():
        raise SystemExit(
            f"PATH D REFUSED: --anchor-phase1b-dir is mandatory for real AppWorld Path D (got {anchor_phase1b_dir!r})."
        )
    verify_path_d_cpu_manifest(
        amendment_id=amendment_id,
        regime=regime,
        num_workers=num_workers,
        anchor_phase1b_dir=anchor_phase1b_dir,
    )
    ranked_sha = hashlib.sha256(
        json.dumps(list(ranked_fams), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if ranked_sha != FROZEN_PATH_D_MANIFEST["dev_ranked_families_sha256"]:
        raise SystemExit(
            f"PATH D 19-FAMILY RANKED MANIFEST MISMATCH: got {ranked_sha}, "
            f"expected {FROZEN_PATH_D_MANIFEST['dev_ranked_families_sha256']}."
        )
    if tuple(ranked_fams[:PATH_D_SCREEN_FAMILY_COUNT]) != PATH_D_EXPECTED_SCREEN_FAMILIES:
        raise SystemExit(
            f"PATH D SCREEN FAMILY MISMATCH: got {tuple(ranked_fams[:PATH_D_SCREEN_FAMILY_COUNT])}, "
            f"expected {PATH_D_EXPECTED_SCREEN_FAMILIES}."
        )
    for req_fam in (*PATH_D_FORK_CONTROL_FAMILIES, PATH_D_ANCHOR_FAMILY):
        if req_fam not in by_fam:
            raise SystemExit(f"PATH D MISSING REQUIRED DEV FAMILY: {req_fam!r} (substitution forbidden!).")
    import appworld, transformers  # type: ignore
    if appworld.__version__ != "0.1.3.post1" or transformers.__version__ != "4.51.3":
        raise SystemExit(
            f"PATH D RUNTIME PIN MISMATCH: appworld={appworld.__version__}, transformers={transformers.__version__}."
        )


def _estimate_standalone_family_seconds(
    fresh_p1_cell_s: Sequence[float],
    fresh_full_cell_s: Sequence[float],
    cands_per_family: int,
    num_workers: int,
) -> float:
    """
    Conservative standalone single-family wall-clock estimate (fixes S2-R2 P0-8):
    For 3 tasks * cands_per_family cells on `num_workers` workers, computes exact standalone wave count
    `ceil(3 * cands / W)` times p90 cell latency for BOTH P1 and Full, with 1.25x safety margin and
    180s floor (NEVER dividing pooled 6-family makespan by 6!).
    """
    def _p90(vals: Sequence[float], default_s: float) -> float:
        if not vals:
            return default_s
        s = sorted(float(v) for v in vals)
        idx = min(len(s) - 1, int(math.ceil(0.90 * len(s))) - 1)
        return max(1.0, s[idx])

    waves = max(1, math.ceil((3 * cands_per_family) / max(1, num_workers)))
    p1_est = waves * _p90(fresh_p1_cell_s, 30.0)
    full_est = waves * _p90(fresh_full_cell_s, 90.0)
    return max(180.0, 1.25 * (p1_est + full_est))


def load_pinned_qwen3_tokenizer(
    model_dir: pathlib.Path,
    *,
    hf_tokenizer_loader: Optional[Any] = None,
) -> HuggingFaceChatTokenizerAdapter:
    """
    Construct the production Qwen3-8B tokenizer adapter using the pinned model's `config.json["vocab_size"]`
    (fixes S2-R9 P0-3 so ALL modes — preflight, Path D, and debug_cpu — share ONE exact model vocabulary bound!).
    """
    cfg_path = pathlib.Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Pinned model config.json missing at {cfg_path}.")
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_vocab = cfg_obj.get("vocab_size")
    if type(cfg_vocab) is not int or cfg_vocab < 1:
        raise ValueError(f"Invalid vocab_size in {cfg_path}: {cfg_vocab!r}.")
    if hf_tokenizer_loader is not None:
        hf_tok = hf_tokenizer_loader(str(model_dir))
    else:
        from transformers import AutoTokenizer  # type: ignore

        hf_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return HuggingFaceChatTokenizerAdapter(hf_tok, MODEL_ID, PINNED_QWEN3_REVISION, vocab_size=cfg_vocab)


def _run_preflight(
    model_dir: pathlib.Path,
    appworld_root: pathlib.Path,
    sglang_url: str,
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    tok = load_pinned_qwen3_tokenizer(model_dir)
    client = SGLangHTTPClient(sglang_url, tokenizer=tok, request_timeout_s=120.0)
    if not client.health_check():
        raise RuntimeError(f"SGLang server unhealthy at {sglang_url}")

    flush_proof = client.verify_flush_with_sentinel(tok)
    tasks = load_real_appworld_tasks(appworld_root, split="dev", family_limit=1)
    assert len(tasks) == 3
    full_h = make_v2_full_harnesses()

    msgs = [("system", full_h[0].system_prompt), ("user", tasks[0].instruction)]
    _, ids_think = tok.render_and_tokenize(msgs, enable_thinking=True)
    _, ids_nothink = tok.render_and_tokenize(msgs, enable_thinking=False)

    client.verify_flush_with_sentinel(tok)
    r_cold = client.generate_from_token_ids(ids_think, "", 128, 0.0, 1.0, 42)
    r_warm = client.generate_from_token_ids(ids_think, "", 128, 0.0, 1.0, 42)
    cold_warm_identical = (
        r_cold.assistant_text == r_warm.assistant_text
        and r_cold.completion_token_ids == r_warm.completion_token_ids
    )

    _, ids_t1 = tok.render_and_tokenize([("system", full_h[0].system_prompt), ("user", tasks[1].instruction)], enable_thinking=True)
    _, ids_t2 = tok.render_and_tokenize([("system", full_h[0].system_prompt), ("user", tasks[2].instruction)], enable_thinking=True)
    client.verify_flush_with_sentinel(tok)
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_target = ex.submit(client.generate_from_token_ids, ids_think, "", 128, 0.0, 1.0, 42)
        f_other1 = ex.submit(client.generate_from_token_ids, ids_t1, "", 128, 0.0, 1.0, 42)
        f_other2 = ex.submit(client.generate_from_token_ids, ids_t2, "", 128, 0.0, 1.0, 42)
        f_other3 = ex.submit(client.generate_from_token_ids, ids_nothink, "", 64, 0.0, 1.0, 42)
        r_batch = f_target.result()
        _ = f_other1.result(), f_other2.result(), f_other3.result()
    serial_batch_identical = (
        r_cold.assistant_text == r_batch.assistant_text
        and r_cold.completion_token_ids == r_batch.completion_token_ids
    )

    report = {
        "mode": "preflight",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "model_id": MODEL_ID,
        "model_revision": PINNED_QWEN3_REVISION,
        "tokenizer_id": tok.tokenizer_id,
        "template_sha256": tok.template_sha256,
        "harness_roster_sha256": compute_harness_roster_sha256(full_h),
        "prompt_protocol_sha256": compute_prompt_protocol_sha256(full_h),
        "parser_sha256": compute_parser_sha256(),
        "flush_sentinel_proof": flush_proof,
        "cold_prompt_tokens": r_cold.prompt_tokens,
        "cold_cached_tokens": r_cold.kv_cached_tokens,
        "warm_cached_tokens": r_warm.kv_cached_tokens,
        "cold_warm_token_identical": cold_warm_identical,
        "serial_mixed_batch_token_identical": serial_batch_identical,
    }
    _write_json(out_dir / "preflight_report.json", report)
    if not (cold_warm_identical and serial_batch_identical):
        raise SystemExit("PREFLIGHT FAILED: Deterministic SGLang FA3 token identity check failed!")
    return report


def _run_path_d_pilot(
    *,
    model_dir: pathlib.Path,
    appworld_root: pathlib.Path,
    sglang_url: str,
    out_dir: pathlib.Path,
    num_workers: int,
    step_timeout_s: float,
    task_timeout_s: float,
    regime: str,
    image_tag: str,
    deadline_epoch: Optional[float],
    anchor_phase1b_dir: Optional[pathlib.Path],
    amendment_id: str,
    pool_backend: str = "appworld",
    use_mock_tokenizer: bool = False,
    dev_extracted_content_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute the precommitted S2-R1 Path D Gated Hybrid Dev Pilot (`dev` ONLY)."""
    t_pilot = time.monotonic()
    expected_digest_kind = APPWORLD_DB_STATE_DIGEST_VERSION if pool_backend == "appworld" else LOCAL_STATE_DIGEST_VERSION

    if use_mock_tokenizer:
        from gateaudit.harnesses import MockTestTokenizer
        tok: Any = MockTestTokenizer()
    else:
        tok = load_pinned_qwen3_tokenizer(model_dir)

    client = SGLangHTTPClient(sglang_url, tokenizer=tok, request_timeout_s=step_timeout_s)
    if not client.health_check():
        raise RuntimeError(f"SGLang server unhealthy at {sglang_url}")

    # Load ALL 57 dev tasks (19 intact families) verifying exact frozen fixture content & task-ID hashes BEFORE opening any task!
    eff_dev_content_sha: str
    if pool_backend == "appworld":
        eff_dev_content_sha = compute_extracted_dev_content_sha256(appworld_root)
        if eff_dev_content_sha != FROZEN_PATH_D_MANIFEST["dev_extracted_content_sha256"]:
            raise SystemExit(
                f"PATH D DEV FIXTURE CONTENT SHA-256 MISMATCH: got {eff_dev_content_sha}, "
                f"expected {FROZEN_PATH_D_MANIFEST['dev_extracted_content_sha256']}."
            )
        if dev_extracted_content_sha256 is not None and dev_extracted_content_sha256 != eff_dev_content_sha:
            raise SystemExit(
                f"PATH D DEV FIXTURE CONTENT SHA-256 LAUNCHER MISMATCH: launcher={dev_extracted_content_sha256}, "
                f"disk={eff_dev_content_sha}."
            )
        all_dev = load_real_appworld_tasks(
            appworld_root,
            split="dev",
            expected_task_ids_sha256=FROZEN_PATH_D_MANIFEST["dev_task_ids_sha256"],
        )
    else:
        from gateaudit.appworld_pool import make_synthetic_appworld_split
        all_dev = make_synthetic_appworld_split("dev")
        eff_dev_content_sha = dev_extracted_content_sha256 or "local_sqlite_synthetic_dev"
    by_fam: Dict[str, List[TaskDescriptor]] = {}
    for td in all_dev:
        by_fam.setdefault(td.family_id, []).append(td)
    for fam in by_fam:
        by_fam[fam].sort(key=lambda x: x.variant_index)

    c_full_h = make_v2_full_harnesses(max_steps=40, max_generation_tokens=4096)
    s_full_h = make_path_d_scaffold_harnesses(mode="full", max_steps=40, max_generation_tokens=4096)
    s_p1_h = make_path_d_scaffold_harnesses(mode="p1", max_steps=12, max_generation_tokens=1024)
    ranked_fams = rank_path_d_families(list(by_fam.keys()))

    # Enforce complete frozen production manifest + pinned anchor references strictly BEFORE GPU Stage B!
    if pool_backend == "appworld":
        if tok.template_sha256 != FROZEN_PATH_D_MANIFEST["template_sha256"]:
            raise SystemExit(
                f"PATH D TOKENIZER CHAT TEMPLATE SHA-256 MISMATCH: got {tok.template_sha256}, "
                f"expected {FROZEN_PATH_D_MANIFEST['template_sha256']}."
            )
        _enforce_frozen_path_d_production_manifest(
            amendment_id=amendment_id,
            regime=regime,
            num_workers=num_workers,
            c_full_h=c_full_h,
            s_full_h=s_full_h,
            s_p1_h=s_p1_h,
            ranked_fams=ranked_fams,
            by_fam=by_fam,
            anchor_phase1b_dir=anchor_phase1b_dir,
        )

    screen_fams = ranked_fams[:PATH_D_SCREEN_FAMILY_COUNT]
    expand_fams = ranked_fams[PATH_D_SCREEN_FAMILY_COUNT:]

    # Require a TRULY empty attempt artifact namespace (reject ANY pre-existing .json/.jsonl file!)
    existing_artifacts = (
        sorted(p.name for p in out_dir.iterdir() if p.is_file() and p.suffix in (".json", ".jsonl"))
        if out_dir.exists()
        else []
    )
    if existing_artifacts:
        raise SystemExit(
            f"PATH D REFUSED: output directory {out_dir} is not an empty attempt namespace "
            f"(found pre-existing artifacts: {existing_artifacts[:8]}). Use a unique attempt_id."
        )

    t1_full_hashes = verify_distinct_turn1_prompts(all_dev, s_full_h, tok)
    t1_p1_hashes = verify_distinct_turn1_prompts(all_dev, s_p1_h, tok)

    config_sha = compute_run_config_sha256(
        mode="path_d_pilot",
        model_id=MODEL_ID,
        model_revision=PINNED_QWEN3_REVISION,
        tokenizer_id=tok.tokenizer_id,
        template_sha256=tok.template_sha256,
        full_harnesses=s_full_h,
        p1_harnesses=s_p1_h,
        regime=regime,
        image_tag=image_tag,
        num_workers=num_workers,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        b_cells=PATH_D_B_CELLS,
        delta=PATH_D_DELTA_STR,
        tie_ranks=PATH_D_TIE_RANKS,
        task_ids=[t.task_id for t in all_dev],
        extra={
            "amendment_id": amendment_id,
            "dev_extracted_content_sha256": eff_dev_content_sha,
            "c_full_roster_sha256": compute_harness_roster_sha256(c_full_h),
            "ranked_families": list(ranked_fams),
            "fork_control_families": list(PATH_D_FORK_CONTROL_FAMILIES),
            "selector_seed": PATH_D_SELECTOR_SEED,
            "audit_seed": PATH_D_AUDIT_SEED,
        },
    )

    provenance = {
        "amendment_id": amendment_id,
        "config_sha256": config_sha,
        "dev_extracted_content_sha256": eff_dev_content_sha,
        "model_id": MODEL_ID,
        "model_revision": PINNED_QWEN3_REVISION,
        "tokenizer_id": tok.tokenizer_id,
        "template_sha256": tok.template_sha256,
        "parser_sha256": compute_parser_sha256(),
        "appworld_protocol_v3_sha256": APPWORLD_PROTOCOL_V3_SHA256,
        "c_roster_sha256": compute_harness_roster_sha256(c_full_h),
        "s_full_roster_sha256": compute_harness_roster_sha256(s_full_h),
        "s_p1_roster_sha256": compute_harness_roster_sha256(s_p1_h),
        "s_full_prompt_protocol_sha256": compute_prompt_protocol_sha256(s_full_h),
        "s_p1_prompt_protocol_sha256": compute_prompt_protocol_sha256(s_p1_h),
        "num_workers": num_workers,
        "b_cells": PATH_D_B_CELLS,
        "delta": PATH_D_DELTA_STR,
        "tie_ranks": list(PATH_D_TIE_RANKS),
        "ranked_families": list(ranked_fams),
        "screen_families": list(screen_fams),
        "distinct_turn1_prompts_verified_tasks": len(t1_full_hashes),
        "distinct_turn1_prompts_p1_verified_tasks": len(t1_p1_hashes),
    }
    _write_json(out_dir / "path_d_provenance.json", provenance)
    print(f"[path_d] Frozen config_sha256={config_sha[:16]}... screen_fams={list(screen_fams)}", flush=True)

    # Convert wall deadline_epoch to monotonic deadline immediately (immune to clock jumps!)
    deadline_mono: Optional[float] = (
        time.monotonic() + (deadline_epoch - time.time()) if deadline_epoch is not None else None
    )

    def _remaining_s() -> float:
        if deadline_mono is None:
            return 1e9
        return max(0.0, deadline_mono - time.monotonic())

    # =========================================================================
    # STAGE B: Dev-Allowlisted Prewarm + Verified Flush + 2-Phase Barrier Isolation
    # =========================================================================
    print("[path_d] === Stage B: Dev-Only Prewarm, Verified Flush & Python+DB Isolation ===", flush=True)
    t_b = time.monotonic()
    prewarm_info = (
        _prewarm_dev_allowlisted_fixtures(appworld_root, [t.task_id for t in all_dev])
        if pool_backend == "appworld"
        else {"skipped": True}
    )
    flush_proof_b = client.verify_flush_with_sentinel(tok)
    if pool_backend == "appworld":
        if not any(t.task_id == PATH_D_PROBE_TASK_ID for t in all_dev):
            raise SystemExit(f"PATH D MISSING REQUIRED PROBE TASK: {PATH_D_PROBE_TASK_ID}")
        probe_task_id = PATH_D_PROBE_TASK_ID
    else:
        probe_task_id = all_dev[0].task_id

    with IsolatedAppWorldPool(
        num_workers=num_workers,
        backend=pool_backend,
        appworld_data_root=appworld_root if pool_backend == "appworld" else None,
    ) as pool:
        iso_report = run_checked_isolation_and_reset_probe(
            pool,
            probe_task_id,
            backend=pool_backend,
            appworld_root=appworld_root if pool_backend == "appworld" else None,
        )
        stage_b = {
            "elapsed_s": round(time.monotonic() - t_b, 2),
            "prewarm": prewarm_info,
            "flush_sentinel_proof": flush_proof_b,
            "isolation_and_reset_probe": iso_report,
        }
        _write_json(out_dir / "stage_b_integrity.json", stage_b)
        print(
            f"[path_d] Stage B PASSED in {stage_b['elapsed_s']}s: flush_eviction={flush_proof_b['verified_eviction']}, "
            f"iso_all_passed={iso_report['all_passed']}, digest_kind={iso_report['digest_kinds']['a']}",
            flush=True,
        )

        # =====================================================================
        # STAGE C: Descriptive 3-Condition Fork Timing Control (Verified Flush at Every Cold Boundary)
        # =====================================================================
        print("[path_d] === Stage C: Clean 3-Condition Fork Timing Control (I_cold, F_cold, F_after_I) ===", flush=True)
        t_c = time.monotonic()
        ctrl_fams = (
            list(PATH_D_FORK_CONTROL_FAMILIES)
            if (pool_backend == "appworld" or all(f in by_fam for f in PATH_D_FORK_CONTROL_FAMILIES))
            else list(ranked_fams[:2])
        )
        block_orders = [
            (ctrl_fams[0], ("F_cold", "I_cold", "F_after_I")),
            (ctrl_fams[1], ("I_cold", "F_after_I", "F_cold")),
        ]
        stage_c_blocks: Dict[str, Any] = {}
        stage_c_intervals: Dict[str, Any] = {}
        stage_c_icold_c0_traces: Dict[str, Dict[str, Any]] = {}
        c0_name = c_full_h[0].name

        for fam_id, arm_order in block_orders:
            fam_tasks = tuple(by_fam[fam_id])
            arm_metrics: Dict[str, CohortRunMetrics] = {}
            arm_summaries: Dict[str, Dict[str, Any]] = {}
            arm_flush_proofs: Dict[str, Any] = {}
            for arm in arm_order:
                if arm in ("I_cold", "F_cold"):
                    # Verify actual KV eviction at EVERY cold boundary!
                    arm_flush_proofs[arm] = client.verify_flush_with_sentinel(tok)
                else:
                    arm_flush_proofs[arm] = {"flushed": False, "reason": "intentional_post_I_warm_carryover_control"}
                print(
                    f"[path_d] Stage C block={fam_id} arm={arm} ({len(fam_tasks)} tasks, worker_ceiling={num_workers})...",
                    flush=True,
                )
                eff_task_to = min(task_timeout_s, max(30.0, _remaining_s() - 30.0))
                if arm == "I_cold":
                    m_obj = run_parallel_independent_cohort(
                        pool=pool,
                        tasks=fam_tasks,
                        harnesses=c_full_h,
                        tokenizer=tok,
                        llm=client,
                        experiment_prefix=f"sc_{fam_id}_icold",
                        step_timeout_s=step_timeout_s,
                        task_timeout_s=eff_task_to,
                        expected_digest_kind=expected_digest_kind,
                    )
                    for td_c in fam_tasks:
                        tr_c0 = m_obj.summaries_by_task_id[td_c.task_id].traces[c0_name]
                        stage_c_icold_c0_traces[td_c.task_id] = {
                            "family_id": fam_id,
                            "harness_name": c0_name,
                            "tgc_pass": int(tr_c0.eval_result.tgc_pass),
                            "prompt_token_hashes": list(tr_c0.prompt_token_hashes),
                            "completion_token_hashes": list(tr_c0.completion_token_hashes),
                        }
                else:
                    m_obj = run_parallel_forked_cohort(
                        pool=pool,
                        tasks=fam_tasks,
                        harnesses=c_full_h,
                        tokenizer=tok,
                        llm=client,
                        experiment_prefix=f"sc_{fam_id}_{arm.lower()}",
                        step_timeout_s=step_timeout_s,
                        task_timeout_s=eff_task_to,
                        expected_digest_kind=expected_digest_kind,
                    )
                arm_metrics[arm] = m_obj
                arm_summaries[arm] = _summarize_cohort_arm(m_obj, fam_id, arm)
                arm_iv_rows = [r.__dict__ for r in m_obj.request_intervals]
                stage_c_intervals[f"{fam_id}_{arm}"] = arm_iv_rows
                # Persist each completed Stage C arm separately immediately so a later arm or
                # equivalence failure never discards earlier diagnostic evidence (fixes S2-R32 P1 #3)!
                _write_json(
                    out_dir / f"stage_c_{fam_id}_{arm}_receipt.json",
                    {
                        "family_id": fam_id,
                        "arm": arm,
                        "arm_order": list(arm_order),
                        "cold_boundary_flush_proof": arm_flush_proofs.get(arm),
                        "summary": arm_summaries[arm],
                        "request_intervals": arm_iv_rows,
                    },
                )
                print(
                    f"[path_d] Stage C block={fam_id} arm={arm} DONE: makespan={arm_summaries[arm]['makespan_s']}s, "
                    f"main={arm_summaries[arm]['total_main_calls']}, sum={arm_summaries[arm]['total_summarizer_calls']}, "
                    f"ft_cached({arm_summaries[arm]['first_touch_denominator_kind']})={arm_summaries[arm]['first_touch_cached_frac']:.3f}",
                    flush=True,
                )

            eq_checks: Dict[str, Any] = {}
            expected_scope = (
                "canonical_python_db_state"
                if pool_backend == "local_sqlite"
                else "canonical_appworld_db_and_transcript"
            )
            for fork_arm in ("F_cold", "F_after_I"):
                per_task_eq: Dict[str, Any] = {}
                for td in fam_tasks:
                    rep = verify_fork_equivalence(
                        arm_metrics["I_cold"].summaries_by_task_id[td.task_id],
                        arm_metrics[fork_arm].summaries_by_task_id[td.task_id],
                        require_full_state_digest=(pool_backend == "local_sqlite"),
                        expected_roster=c_full_h,
                    )
                    per_task_eq[td.task_id] = {
                        "verdict": rep.verdict,
                        "equivalence_scope": rep.equivalence_scope,
                        "llm_calls_saved": rep.llm_calls_saved,
                        "mismatches": list(rep.mismatches),
                        "inconclusive_reasons": list(rep.inconclusive_reasons),
                    }
                    if rep.verdict != "equivalent" or rep.equivalence_scope != expected_scope:
                        raise RuntimeError(
                            f"Stage C fork equivalence FAILED on ({fam_id}, {fork_arm}, {td.task_id}): "
                            f"verdict={rep.verdict!r}, scope={rep.equivalence_scope!r}"
                        )
                eq_checks[fork_arm] = per_task_eq

            # Gate Stage C speed claims strictly on exact integer monotonic nanoseconds (round only for display)!
            ic_ns = int(arm_summaries["I_cold"]["makespan_ns_raw"])
            fc_ns = int(arm_summaries["F_cold"]["makespan_ns_raw"])
            fa_ns = int(arm_summaries["F_after_I"]["makespan_ns_raw"])
            ic_raw = ic_ns / 1e9
            fc_raw = fc_ns / 1e9
            fa_raw = fa_ns / 1e9
            stage_c_blocks[fam_id] = {
                "arm_order": list(arm_order),
                "cold_boundary_flush_proofs": arm_flush_proofs,
                "arms": arm_summaries,
                "equivalence_checks": eq_checks,
                "clean_fork_saving_s": round(ic_raw - fc_raw, 3),
                "clean_fork_saving_pct": round((ic_raw - fc_raw) / max(1e-9, ic_raw), 4),
                "cache_carryover_s": round(fc_raw - fa_raw, 3),
                "cache_carryover_pct_of_fcold": round((fc_raw - fa_raw) / max(1e-9, fc_raw), 4),
                "cold_fork_faster": fc_ns < ic_ns,
            }

        block_pairs_ns = [
            (int(b["arms"]["I_cold"]["makespan_ns_raw"]), int(b["arms"]["F_cold"]["makespan_ns_raw"]))
            for b in stage_c_blocks.values()
        ]
        both_favor_cold_fork, retain_pilot_speed_claim = evaluate_stage_c_speed_gate(block_pairs_ns)
        pooled_ic_ns = sum(ic for ic, _ in block_pairs_ns)
        pooled_fc_ns = sum(fc for _, fc in block_pairs_ns)
        pooled_fa_ns = sum(int(b["arms"]["F_after_I"]["makespan_ns_raw"]) for b in stage_c_blocks.values())
        pooled_ic_raw = pooled_ic_ns / 1e9
        pooled_fc_raw = pooled_fc_ns / 1e9
        pooled_fa_raw = pooled_fa_ns / 1e9
        pooled_clean_pct_raw = (pooled_ic_ns - pooled_fc_ns) / max(1, pooled_ic_ns)

        stage_c = {
            "elapsed_s": round(time.monotonic() - t_c, 2),
            "scope_note": "Descriptive diagnostic comparison on two extreme families with fixed reversed arm orders; equal worker ceiling (8), not equal simultaneous initial requests.",
            "control_families": ctrl_fams,
            "blocks": stage_c_blocks,
            "pooled": {
                "I_cold_s": round(pooled_ic_raw, 3),
                "F_cold_s": round(pooled_fc_raw, 3),
                "F_after_I_s": round(pooled_fa_raw, 3),
                "clean_fork_saving_s": round(pooled_ic_raw - pooled_fc_raw, 3),
                "clean_fork_saving_pct": round(pooled_clean_pct_raw, 4),
                "clean_fork_saving_pct_raw": pooled_clean_pct_raw,
                "cache_carryover_s": round(pooled_fc_raw - pooled_fa_raw, 3),
                "both_blocks_favor_cold_fork": both_favor_cold_fork,
                "retain_pilot_speed_claim": retain_pilot_speed_claim,
            },
        }
        _write_json(out_dir / "stage_c_fork_control.json", stage_c)
        _write_json(out_dir / "stage_c_request_intervals.json", stage_c_intervals)
        print(
            f"[path_d] Stage C DONE in {stage_c['elapsed_s']}s: I_cold={pooled_ic_raw:.1f}s, F_cold={pooled_fc_raw:.1f}s, "
            f"F_after_I={pooled_fa_raw:.1f}s, clean_saving={pooled_clean_pct_raw*100:.1f}%, "
            f"retain_pilot_speed_claim={retain_pilot_speed_claim}",
            flush=True,
        )

        # =====================================================================
        # STAGE D: Fresh Anchor Verification + Precommitted 4-Scaffold Screen + Gated Expansion
        # =====================================================================
        print("[path_d] === Stage D: Precommitted 4-Scaffold Turn-1-Distinct Screen ===", flush=True)
        t_d = time.monotonic()
        ckpt_d_p1 = out_dir / "stage_d_p1_cells.jsonl"
        ckpt_d_full = out_dir / "stage_d_full_cells.jsonl"
        ckpt_lock = threading.Lock()
        done_d_p1: Dict[Tuple[str, int], Dict[str, Any]] = {}
        done_d_full: Dict[Tuple[str, int], Dict[str, Any]] = {}

        # Load and cryptographically verify historical Phase-1b C0 reference files (strictly pinned SHA-256!)
        c0_ref_full: Dict[str, Dict[str, Any]] = {}
        c0_ref_p1: Dict[str, Dict[str, Any]] = {}
        hist_full_sha: Optional[str] = None
        hist_p1_sha: Optional[str] = None
        if anchor_phase1b_dir is not None and anchor_phase1b_dir.is_dir():
            p_full = anchor_phase1b_dir / "phase1b_full_cells.jsonl"
            p_p1 = anchor_phase1b_dir / "phase1b_p1_cells.jsonl"
            if p_full.exists() and p_p1.exists():
                hist_full_sha = _file_sha256(p_full)
                hist_p1_sha = _file_sha256(p_p1)
                if pool_backend == "appworld":
                    if hist_full_sha != FROZEN_PATH_D_MANIFEST["phase1b_full_jsonl_sha256"]:
                        raise RuntimeError(
                            f"Historical phase1b_full_cells.jsonl SHA-256 mismatch: {hist_full_sha} "
                            f"!= {FROZEN_PATH_D_MANIFEST['phase1b_full_jsonl_sha256']}"
                        )
                    if hist_p1_sha != FROZEN_PATH_D_MANIFEST["phase1b_p1_jsonl_sha256"]:
                        raise RuntimeError(
                            f"Historical phase1b_p1_cells.jsonl SHA-256 mismatch: {hist_p1_sha} "
                            f"!= {FROZEN_PATH_D_MANIFEST['phase1b_p1_jsonl_sha256']}"
                        )
                raw_f = _load_checkpoint_map(p_full, ("task_id", "candidate"), expected_config_sha256=None)
                raw_p = _load_checkpoint_map(p_p1, ("task_id", "candidate"), expected_config_sha256=None)
                for (tid, cand), rec in raw_f.items():
                    if cand == 0:
                        c0_ref_full[tid] = rec
                for (tid, cand), rec in raw_p.items():
                    if cand == 0:
                        c0_ref_p1[tid] = rec

        def _exec_cells_fresh(
            target_tasks: Sequence[TaskDescriptor],
            cand_indices: Sequence[int],
            harnesses_seq: Sequence[HarnessConfig],
            phase: str,
            label_tag: str,
            ckpt_path: pathlib.Path,
            done_map: Dict[Tuple[str, int], Dict[str, Any]],
        ) -> Tuple[float, List[float]]:
            todo = [(td, c) for td in target_tasks for c in cand_indices]
            for td, c in todo:
                if (td.task_id, c) in done_map:
                    raise RuntimeError(
                        f"Refusing duplicate execution for already-recorded ({td.task_id}, {c}) in phase={phase!r}."
                    )
            if not todo:
                return 0.0, []
            t_p = time.monotonic()
            slot_q: std_queue.Queue[int] = std_queue.Queue()
            for s in range(pool.num_workers):
                slot_q.put(s)
            cell_durations_s: List[float] = []

            stop_event = threading.Event()
            active_lock = threading.Lock()
            active_clients: List[Any] = []
            job_cond = threading.Condition()
            registered_jobs: Dict[Tuple[str, int], Dict[str, Any]] = {}
            late_reconcile_lock_d = threading.Lock()
            stage_d_aborted_with_active: List[bool] = [False]
            unaccounted_receipt_path_d = out_dir / f"stage_d_{phase}_unaccounted_workers.json"
            unaccounted_entries_by_key_d: Dict[Tuple[str, int], Dict[str, Any]] = {}
            verified_ckpt_bytes: List[int] = [
                int(ckpt_path.stat().st_size) if ckpt_path.exists() else 0
            ]

            def _job(
                pair: Tuple[TaskDescriptor, int], job_state: Dict[str, Any]
            ) -> Tuple[str, int, Dict[str, Any], float]:
                td, c = pair
                with job_cond:
                    if stop_event.is_set() or job_state["state"] == "aborted_queued":
                        job_state["state"] = "skipped"
                        job_state["done"].set()
                        job_cond.notify_all()
                        raise _SiblingBatchAborted(
                            f"Stage D {phase} cell ({td.task_id}, {c}) skipped after sibling fault."
                        )
                    job_state["state"] = "started"
                    job_state["thread"] = threading.current_thread()
                s_idx: Optional[int] = None
                sc: Any = None
                job_completed_ok = False
                job_err_str: Optional[str] = None
                try:
                    if stop_event.is_set():
                        raise _SiblingBatchAborted(
                            f"Stage D {phase} cell ({td.task_id}, {c}) aborted after sibling fault."
                        )
                    s_idx = slot_q.get()
                    if stop_event.is_set():
                        raise _SiblingBatchAborted(
                            f"Stage D {phase} cell ({td.task_id}, {c}) aborted after sibling fault."
                        )
                    rem_now = _remaining_s()
                    if rem_now < 45.0:
                        raise AllocationDeadlineReached(
                            f"Absolute allocation deadline reached before cell ({td.task_id}, {c})."
                        )
                    eff_to = min(task_timeout_s, max(30.0, rem_now - 30.0))
                    h = harnesses_seq[c]
                    sc = client.scoped_client(arm_tag=f"sd_{label_tag}", task_id=td.task_id, branch_name=h.name)
                    with job_cond:
                        job_state["sc"] = sc
                    with active_lock:
                        if stop_event.is_set():
                            raise _SiblingBatchAborted(
                                f"Stage D {phase} cell ({td.task_id}, {c}) aborted after sibling fault."
                            )
                        active_clients.append(sc)
                    ft: Dict[str, int] = {}
                    tc0 = time.monotonic()
                    tr = run_single_live_cell(
                        pool=pool,
                        slot_index=s_idx,
                        task=td,
                        harness=h,
                        tokenizer=tok,
                        llm=sc,
                        summarizer=None,
                        experiment_prefix=f"sd_{label_tag}_{td.task_id}_c{c}",
                        step_timeout_s=step_timeout_s,
                        task_timeout_s=eff_to,
                        first_touch_out=ft,
                    )
                    dur_s = time.monotonic() - tc0
                    # Shared strict outcome validator rejects bool/float tgc_pass (`True`/`1.0`),
                    # non-ok status, timed_out=True, non-null error, and digest_kind mismatch (fixes S2-R16 P1 #2)!
                    try:
                        _require_strict_ok_binary_outcome(tr, expected_digest_kind=expected_digest_kind)
                    except RuntimeError as v_exc:
                        raise RuntimeError(
                            f"Stage D {phase} non-OK cell ({td.task_id}, {h.name}): {v_exc}"
                        ) from v_exc
                    if tr.eval_result.recoverable_step_errors:
                        raise RuntimeError(
                            f"Stage D {phase} non-OK cell ({td.task_id}, {h.name}): "
                            f"recoverable_step_errors={tr.eval_result.recoverable_step_errors!r}"
                        )
                    rec = {
                        "candidate": c,
                        "label_source": "fresh_path_d",
                        **_summarize_trace(tr, phase=phase, first_touch=ft, config_sha256=config_sha),
                    }
                    job_completed_ok = True
                    # Publish validated worker result directly under `ckpt_lock` BEFORE returning so
                    # partial batch submission failures (or enqueue-then-raise) NEVER lose completed
                    # Stage D cells — unless the controller already aborted past drain deadline (fixes S2-R31 P0-4 & S2-R33 P0-5)!
                    with late_reconcile_lock_d:
                        late_aborted = stage_d_aborted_with_active[0]
                    if not late_aborted:
                        with ckpt_lock:
                            completed_jobs_by_key.setdefault((td.task_id, c), (td.task_id, c, rec, dur_s))
                    return td.task_id, c, rec, dur_s
                except BaseException as j_exc:
                    job_err_str = f"{type(j_exc).__name__}: {j_exc}"
                    raise
                finally:
                    sc_snap_d: Dict[str, int] = _read_scoped_usage_snapshot(sc)
                    if sc is not None:
                        with active_lock:
                            try:
                                active_clients.remove(sc)
                            except ValueError:
                                pass
                    if s_idx is not None:
                        slot_q.put(s_idx)
                    # Reconcile late completion ONCE into the diagnostic unaccounted-workers receipt
                    # without mutating scored checkpoints after abort (fixes S2-R33 P0-5)!
                    with late_reconcile_lock_d:
                        unacc_ent = unaccounted_entries_by_key_d.get((td.task_id, c))
                        if (
                            stage_d_aborted_with_active[0]
                            and unacc_ent is not None
                            and not unacc_ent.get("late_completion_reconciled")
                        ):
                            unacc_ent["worker_still_active"] = False
                            unacc_ent["has_unknown_llm_usage"] = False
                            unacc_ent["llm_calls_issued"] = int(sc_snap_d["calls_issued"])
                            unacc_ent["llm_calls_completed"] = int(sc_snap_d["calls_completed"])
                            unacc_ent["llm_calls_failed"] = int(sc_snap_d["calls_failed"])
                            unacc_ent["llm_calls_outstanding"] = int(sc_snap_d["calls_outstanding"])
                            unacc_ent["late_completion_reconciled"] = True
                            unacc_ent["late_completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                            unacc_ent["late_known_outcome_valid"] = bool(job_completed_ok)
                            unacc_ent["late_error"] = job_err_str
                            unacc_ent["known_llm_calls_completed"] = int(sc_snap_d["calls_completed"])
                            unacc_ent["known_prompt_tokens"] = int(sc_snap_d["completed_prompt_tokens"])
                            unacc_ent["known_completion_tokens"] = int(sc_snap_d["completed_completion_tokens"])
                            unacc_ent["known_kv_cached_tokens"] = int(sc_snap_d["completed_kv_cached_tokens"])
                            try:
                                _write_json(
                                    unaccounted_receipt_path_d,
                                    {
                                        "schema_version": "stage_d_unaccounted_workers_v1",
                                        "phase": phase,
                                        "label_tag": label_tag,
                                        "config_sha256": config_sha,
                                        "workers": list(unaccounted_entries_by_key_d.values()),
                                    },
                                )
                            except Exception:
                                pass
                    with job_cond:
                        job_state["state"] = "finished"
                        job_state["done"].set()
                        job_cond.notify_all()

            completed_jobs_by_key: Dict[Tuple[str, int], Tuple[str, int, Dict[str, Any], float]] = {}
            recorded_dur_keys: set[Tuple[str, int]] = set()
            first_exc: Optional[BaseException] = None
            abort_started_mono_d: List[Optional[float]] = [None]
            futs: List[Any] = []

            def _record_first_exc(exc: BaseException) -> None:
                nonlocal first_exc
                if first_exc is None:
                    first_exc = exc
                elif isinstance(first_exc, (AllocationDeadlineReached, _SiblingBatchAborted)) and not isinstance(
                    exc, (AllocationDeadlineReached, _SiblingBatchAborted, FutureCancelledError)
                ):
                    # Real infrastructure/cell/checkpoint faults ALWAYS override deadline truncation or skip!
                    first_exc = exc
                if abort_started_mono_d[0] is None:
                    abort_started_mono_d[0] = time.monotonic()
                with job_cond:
                    stop_event.set()
                # On graceful `AllocationDeadlineReached`, skip queued cells while allowing
                # already-in-flight sibling cells to finish & checkpoint cleanly (so cancellation
                # never synthesizes a false transport error or masks a FIXED-ORACLE CONTRADICTION!).
                # On real faults / interrupts, actively cancel in-flight sibling HTTP requests.
                if not isinstance(first_exc, (AllocationDeadlineReached, _SiblingBatchAborted)):
                    with active_lock:
                        for ac in list(active_clients):
                            try:
                                ac.cancel_active()
                            except Exception:
                                pass
                for rem_f in futs:
                    rem_f.cancel()

            def _stage_d_rows_match_ignoring_diag(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> bool:
                """Compare complete Stage D checkpoint rows ignoring ONLY the diagnostic `batch_incomplete` flag."""
                norm_a = {k: v for k, v in row_a.items() if k != "batch_incomplete"}
                norm_b = {k: v for k, v in row_b.items() if k != "batch_incomplete"}
                return norm_a == norm_b

            def _sync_done_map_from_verified_prefix_locked() -> set[Tuple[str, int]]:
                """
                Rebuild any missing `(task_id, candidate)` index entries in `done_map` directly from
                the verified on-disk prefix `ckpt_path[:verified_ckpt_bytes[0]]` so `verified_ckpt_bytes`
                and `done_map` behave as ONE recoverable state regardless of which publication boundary
                was interrupted (fixes S2-R33 P0-4).
                """
                if not ckpt_path.exists():
                    verified_ckpt_bytes[0] = 0
                    return set()
                cur_file_sz = int(ckpt_path.stat().st_size)
                if cur_file_sz < verified_ckpt_bytes[0]:
                    verified_ckpt_bytes[0] = cur_file_sz
                prefix_keys: set[Tuple[str, int]] = set()
                if verified_ckpt_bytes[0] <= 0:
                    return prefix_keys
                with ckpt_path.open("rb") as fh_p:
                    prefix_bytes = fh_p.read(verified_ckpt_bytes[0])
                for raw_ln in prefix_bytes.decode("utf-8").splitlines():
                    s_ln = raw_ln.strip()
                    if not s_ln:
                        continue
                    obj_p = json.loads(s_ln)
                    if (
                        isinstance(obj_p, dict)
                        and type(obj_p.get("task_id")) is str
                        and type(obj_p.get("candidate")) is int
                    ):
                        k_p = (str(obj_p["task_id"]), int(obj_p["candidate"]))
                        prefix_keys.add(k_p)
                        if k_p not in done_map:
                            done_map[k_p] = obj_p
                return prefix_keys

            def _reconcile_ckpt_tail_locked(
                expected_tid: Optional[str] = None,
                expected_c: Optional[int] = None,
                expected_rec: Optional[Mapping[str, Any]] = None,
                *,
                validated_by_key: Optional[Mapping[Tuple[str, int], Tuple[str, int, Dict[str, Any], float]]] = None,
                truncate_unverified_tail: bool = False,
            ) -> Optional[Dict[str, Any]]:
                """
                Reconcile the verified on-disk prefix AND any trailing bytes appended to `ckpt_path`
                past `verified_ckpt_bytes[0]` across ALL interruption boundaries (fixes S2-R32 P0-4,
                S2-R33 P0-4, & S2-R34 P0-6):
                  1. Always synchronize `done_map` from `ckpt_path[:verified_ckpt_bytes[0]]` first.
                  2. NEVER promote a new trailing suffix key into `done_map` without comparing its
                     COMPLETE row against a validated worker result (`expected_rec` or `validated_by_key`,
                     allowing only the diagnostic `batch_incomplete` field to differ)!
                  3. A `done_map` hit NEVER bypasses full-row comparison against `expected_rec`!
                  4. Trailing bytes already exactly equal to `done_map[k]` (interrupted between
                     `done_map[k] = rec_out` and `verified_ckpt_bytes[0]` update) advance
                     `verified_ckpt_bytes[0]` cleanly without truncating or duplicating.
                  5. Any partial/corrupt trailing suffix, conflicting row, duplicate key, or
                     (on final sweep with `truncate_unverified_tail=True`) leftover unverified suffix
                     is truncated cleanly back to `verified_ckpt_bytes[0]` via `os.truncate`.
                """
                if not ckpt_path.exists():
                    verified_ckpt_bytes[0] = 0
                    return None
                prefix_keys = _sync_done_map_from_verified_prefix_locked()
                if (
                    expected_tid is not None
                    and expected_c is not None
                    and expected_rec is not None
                    and (expected_tid, expected_c) in done_map
                ):
                    if not _stage_d_rows_match_ignoring_diag(done_map[(expected_tid, expected_c)], expected_rec):
                        if (expected_tid, expected_c) in prefix_keys:
                            raise RuntimeError(
                                f"Stage D checkpoint contradiction on ({expected_tid!r}, {expected_c}): "
                                f"verified on-disk prefix disagrees with validated worker result."
                            )
                        done_map.pop((expected_tid, expected_c), None)
                        os.truncate(ckpt_path, verified_ckpt_bytes[0])
                        return None
                cur_sz = int(ckpt_path.stat().st_size)
                if cur_sz <= verified_ckpt_bytes[0]:
                    if expected_tid is not None and expected_c is not None:
                        return done_map.get((expected_tid, expected_c))
                    return None
                with ckpt_path.open("rb") as fh_r:
                    fh_r.seek(verified_ckpt_bytes[0])
                    tail_bytes = fh_r.read()
                parsed_rows: List[Dict[str, Any]] = []
                tail_ok = bool(tail_bytes) and tail_bytes.endswith(b"\n")
                if tail_ok:
                    try:
                        tail_text = tail_bytes.decode("utf-8")
                        for raw_ln in tail_text.splitlines():
                            s_ln = raw_ln.strip()
                            if not s_ln:
                                tail_ok = False
                                break
                            obj_ln = json.loads(s_ln)
                            if (
                                not isinstance(obj_ln, dict)
                                or type(obj_ln.get("task_id")) is not str
                                or type(obj_ln.get("candidate")) is not int
                                or obj_ln.get("phase") != phase
                                or obj_ln.get("config_sha256") != config_sha
                                or obj_ln.get("status") != "ok"
                                or type(obj_ln.get("tgc_pass")) is not int
                                or obj_ln.get("tgc_pass") not in (0, 1)
                            ):
                                tail_ok = False
                                break
                            parsed_rows.append(obj_ln)
                    except Exception:
                        tail_ok = False
                if not tail_ok or not parsed_rows:
                    os.truncate(ckpt_path, verified_ckpt_bytes[0])
                    return None
                # Build lookup of validated worker results available for full-row verification
                val_lookup: Dict[Tuple[str, int], Tuple[Mapping[str, Any], Optional[float]]] = {}
                if validated_by_key is not None:
                    for k_v, (_t_v, _c_v, rec_v, dur_v) in validated_by_key.items():
                        val_lookup[k_v] = (rec_v, dur_v)
                if expected_tid is not None and expected_c is not None and expected_rec is not None:
                    val_lookup[(expected_tid, expected_c)] = (expected_rec, None)
                # Generic sweep without ANY validated worker results MUST NOT promote new suffix keys!
                if not val_lookup:
                    seen_g: set[Tuple[str, int]] = set()
                    all_already_verified_in_map = True
                    for obj_ln in parsed_rows:
                        k_ln = (str(obj_ln["task_id"]), int(obj_ln["candidate"]))
                        if k_ln in prefix_keys or k_ln in seen_g:
                            os.truncate(ckpt_path, verified_ckpt_bytes[0])
                            return None
                        seen_g.add(k_ln)
                        if k_ln in done_map:
                            if obj_ln != done_map[k_ln]:
                                os.truncate(ckpt_path, verified_ckpt_bytes[0])
                                return None
                        else:
                            all_already_verified_in_map = False
                    if all_already_verified_in_map:
                        verified_ckpt_bytes[0] = cur_sz
                    elif truncate_unverified_tail:
                        os.truncate(ckpt_path, verified_ckpt_bytes[0])
                    return None
                # Validate EVERY trailing row against `done_map` OR `val_lookup` (complete row match
                # ignoring only diagnostic `batch_incomplete`, plus Stage C C0 vs Stage D S0 gate)!
                seen_tail_keys: set[Tuple[str, int]] = set()
                for obj_ln in parsed_rows:
                    k_ln = (str(obj_ln["task_id"]), int(obj_ln["candidate"]))
                    if k_ln in prefix_keys or k_ln in seen_tail_keys:
                        os.truncate(ckpt_path, verified_ckpt_bytes[0])
                        return None
                    if k_ln in done_map:
                        if obj_ln != done_map[k_ln]:
                            os.truncate(ckpt_path, verified_ckpt_bytes[0])
                            return None
                    elif k_ln in val_lookup:
                        exp_r_k, _exp_d_k = val_lookup[k_ln]
                        if not _stage_d_rows_match_ignoring_diag(obj_ln, exp_r_k):
                            os.truncate(ckpt_path, verified_ckpt_bytes[0])
                            return None
                        if phase == "full" and k_ln[1] == 0 and k_ln[0] in stage_c_icold_c0_traces:
                            c0_tr = stage_c_icold_c0_traces[k_ln[0]]
                            if (
                                int(c0_tr["tgc_pass"]) != int(obj_ln["tgc_pass"])
                                or list(c0_tr["prompt_token_hashes"]) != list(obj_ln["prompt_token_hashes"])
                                or list(c0_tr["completion_token_hashes"]) != list(obj_ln["completion_token_hashes"])
                            ):
                                os.truncate(ckpt_path, verified_ckpt_bytes[0])
                                return None
                    else:
                        # Unverified trailing row for a key without any validated worker result!
                        os.truncate(ckpt_path, verified_ckpt_bytes[0])
                        return None
                    seen_tail_keys.add(k_ln)
                for obj_ln in parsed_rows:
                    k_ln = (str(obj_ln["task_id"]), int(obj_ln["candidate"]))
                    done_map[k_ln] = obj_ln
                    if k_ln in val_lookup and val_lookup[k_ln][1] is not None and k_ln not in recorded_dur_keys:
                        recorded_dur_keys.add(k_ln)
                        cell_durations_s.append(float(val_lookup[k_ln][1]))  # type: ignore[arg-type]
                verified_ckpt_bytes[0] = cur_sz
                if expected_tid is not None and expected_c is not None:
                    return done_map.get((expected_tid, expected_c))
                return None

            def _commit_completed_job_once(tid: str, c: int, rec: Dict[str, Any], dur_s: float) -> None:
                with ckpt_lock:
                    existing_tail = _reconcile_ckpt_tail_locked(tid, c, rec)
                    if (tid, c) in done_map:
                        # `_reconcile_ckpt_tail_locked` already cross-checked full-row equality!
                        if existing_tail is not None and (tid, c) not in recorded_dur_keys:
                            recorded_dur_keys.add((tid, c))
                            cell_durations_s.append(dur_s)
                        return
                    rec_out = dict(rec)
                    if first_exc is not None:
                        rec_out["batch_incomplete"] = True
                    # Fail-closed fixed-oracle overlap check BEFORE accepting ANY completed Full S0 cell,
                    # including cells drained after a sibling hits AllocationDeadlineReached (fixes S2-R14 P0-4)!
                    if phase == "full" and c == 0 and tid in stage_c_icold_c0_traces:
                        c0_tr = stage_c_icold_c0_traces[tid]
                        if (
                            int(c0_tr["tgc_pass"]) != int(rec_out["tgc_pass"])
                            or list(c0_tr["prompt_token_hashes"]) != list(rec_out["prompt_token_hashes"])
                            or list(c0_tr["completion_token_hashes"]) != list(rec_out["completion_token_hashes"])
                        ):
                            raise RuntimeError(
                                f"FIXED-ORACLE CONTRADICTION: Stage C independent C0_full_history != "
                                f"Stage D fresh Full S0_anchor_v3 on overlapping task {tid!r} "
                                f"(stage_c_tgc={c0_tr['tgc_pass']}, stage_d_tgc={rec_out['tgc_pass']})."
                            )
                    _append_jsonl(ckpt_path, rec_out)
                    done_map[(tid, c)] = rec_out
                    verified_ckpt_bytes[0] = int(ckpt_path.stat().st_size)
                    if (tid, c) not in recorded_dur_keys:
                        recorded_dur_keys.add((tid, c))
                        cell_durations_s.append(dur_s)

            # Start abort deadline at FIRST fault and NEVER block inside `ThreadPoolExecutor.__exit__(wait=True)`
            # or `as_completed(...)` before running bounded drain & persisting active-worker receipts
            # (fixes S2-R32 P0-3 & S2-R34 P0-3)!
            ex_d: Optional[ThreadPoolExecutor] = None
            try:
                ex_d = ThreadPoolExecutor(max_workers=pool.num_workers)
                try:
                    for pair in todo:
                        td_p, c_p = pair
                        with job_cond:
                            if stop_event.is_set():
                                break
                            j_state: Dict[str, Any] = {
                                "key": (td_p.task_id, c_p),
                                "state": "queued",
                                "thread": None,
                                "done": threading.Event(),
                            }
                            registered_jobs[(td_p.task_id, c_p)] = j_state
                        try:
                            futs.append(ex_d.submit(_job, pair, j_state))
                        except BaseException:
                            with job_cond:
                                stop_event.set()
                                if j_state["state"] == "queued":
                                    j_state["state"] = "aborted_queued"
                                    j_state["done"].set()
                                    job_cond.notify_all()
                            raise
                    pending_futs_d = set(futs)
                    while pending_futs_d and first_exc is None:
                        done_batch_d, pending_futs_d = cf_wait(
                            pending_futs_d, timeout=0.05, return_when=FIRST_COMPLETED
                        )
                        for fut in done_batch_d:
                            try:
                                tid, c, rec, dur_s = fut.result()
                                _commit_completed_job_once(tid, c, rec, dur_s)
                            except BaseException as exc:
                                _record_first_exc(exc)
                                break
                        if stop_event.is_set() and first_exc is None:
                            if abort_started_mono_d[0] is None:
                                abort_started_mono_d[0] = time.monotonic()
                            break
                except BaseException as outer_exc:
                    _record_first_exc(outer_exc)
                if first_exc is None and not stop_event.is_set():
                    ex_d.__exit__(None, None, None)
                else:
                    ex_d.shutdown(wait=False, cancel_futures=True)
            except BaseException as exec_exit_exc:
                _record_first_exc(exec_exit_exc)
                if ex_d is not None:
                    try:
                        ex_d.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass

            # Drain EVERY actually-started worker (registered OR unregistered!) starting from the exact
            # first-fault timestamp BEFORE harvesting checkpoints!
            drain_base_d = abort_started_mono_d[0] if abort_started_mono_d[0] is not None else time.monotonic()
            drain_deadline_d = drain_base_d + max(5.0, min(60.0, float(step_timeout_s)))
            try:
                while True:
                    with job_cond:
                        pending_d = [
                            j for j in registered_jobs.values()
                            if j["state"] == "started" and not j["done"].is_set()
                        ]
                        if not pending_d:
                            break
                        rem_dd = drain_deadline_d - time.monotonic()
                        if rem_dd <= 0.0:
                            break
                        job_cond.wait(timeout=min(0.05, rem_dd))
                    if first_exc is not None and not isinstance(
                        first_exc, (AllocationDeadlineReached, _SiblingBatchAborted)
                    ):
                        with active_lock:
                            for ac in list(active_clients):
                                try:
                                    ac.cancel_active()
                                except Exception:
                                    pass
                for j in list(registered_jobs.values()):
                    t_j = j.get("thread")
                    if t_j is not None and t_j is not threading.current_thread() and t_j.is_alive():
                        rem_jd = max(0.0, drain_deadline_d - time.monotonic())
                        if rem_jd > 0.0:
                            t_j.join(timeout=min(5.0, rem_jd))
            except BaseException as drain_d_exc:
                _record_first_exc(drain_d_exc)

            unaccounted_d: List[Tuple[str, int]] = []
            with late_reconcile_lock_d:
                with job_cond:
                    unaccounted_jobs_d = [
                        j
                        for j in registered_jobs.values()
                        if j["state"] == "started" and not j["done"].is_set()
                    ]
                    unaccounted_d = [j["key"] for j in unaccounted_jobs_d]
                if unaccounted_d:
                    stage_d_aborted_with_active[0] = True
                    abort_utc_d = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    for j_u in unaccounted_jobs_d:
                        k_u = j_u["key"]
                        snap_u = _read_scoped_usage_snapshot(j_u.get("sc"))
                        unaccounted_entries_by_key_d[k_u] = {
                            "job_id": f"{k_u[0]}:{int(k_u[1])}",
                            "task_id": str(k_u[0]),
                            "candidate": int(k_u[1]),
                            "phase": phase,
                            "label_tag": label_tag,
                            "status": "worker_still_active_at_abort",
                            "worker_still_active": True,
                            "has_unknown_llm_usage": True,
                            "llm_calls_issued": snap_u["calls_issued"],
                            "llm_calls_completed": snap_u["calls_completed"],
                            "llm_calls_failed": snap_u["calls_failed"],
                            "llm_calls_outstanding": snap_u["calls_outstanding"],
                            "known_llm_calls_completed": snap_u["calls_completed"],
                            "known_prompt_tokens": snap_u["completed_prompt_tokens"],
                            "known_completion_tokens": snap_u["completed_completion_tokens"],
                            "known_kv_cached_tokens": snap_u["completed_kv_cached_tokens"],
                            "aborted_utc": abort_utc_d,
                            "late_completion_reconciled": False,
                            "late_completed_utc": None,
                            "late_known_outcome_valid": None,
                            "late_error": None,
                        }
                    try:
                        _write_json(
                            unaccounted_receipt_path_d,
                            {
                                "schema_version": "stage_d_unaccounted_workers_v1",
                                "phase": phase,
                                "label_tag": label_tag,
                                "config_sha256": config_sha,
                                "workers": list(unaccounted_entries_by_key_d.values()),
                            },
                        )
                    except Exception:
                        pass
            if unaccounted_d and first_exc is None:
                _record_first_exc(
                    RuntimeError(
                        f"Stage D {phase} batch aborted with unaccounted active worker(s): {unaccounted_d}"
                    )
                )
            if unaccounted_d and first_exc is not None:
                try:
                    setattr(first_exc, "unaccounted_started_workers", tuple(unaccounted_d))
                    setattr(first_exc, "unaccounted_workers_receipt_path", str(unaccounted_receipt_path_d))
                except Exception:
                    pass

            # Reconcile verified prefix & trailing rows ONLY against the complete set of validated
            # worker results (NEVER promoting unverified suffix keys before comparing against
            # validated worker results!), then commit/cross-check every completed job once!
            try:
                validated_harvest_d: Dict[Tuple[str, int], Tuple[str, int, Dict[str, Any], float]] = {}
                for fut in futs:
                    if fut.done() and not fut.cancelled():
                        try:
                            tid_h, c_h, rec_h, dur_h = fut.result()
                            validated_harvest_d.setdefault((tid_h, c_h), (tid_h, c_h, rec_h, dur_h))
                        except BaseException as exc:
                            _record_first_exc(exc)
                with ckpt_lock:
                    for k_p, tup_p in completed_jobs_by_key.items():
                        validated_harvest_d.setdefault(k_p, tup_p)
                    _reconcile_ckpt_tail_locked(validated_by_key=validated_harvest_d)
                for tid, c, rec, dur_s in validated_harvest_d.values():
                    try:
                        _commit_completed_job_once(tid, c, rec, dur_s)
                    except BaseException as exc:
                        _record_first_exc(exc)
            finally:
                try:
                    with ckpt_lock:
                        _reconcile_ckpt_tail_locked(truncate_unverified_tail=True)
                except Exception:
                    pass
            if first_exc is not None:
                raise first_exc
            return time.monotonic() - t_p, cell_durations_s

        def _verify_same_run_stage_c_c0_vs_stage_d_s0(
            target_tids: Sequence[str], *, require_all_present: bool = False
        ) -> Dict[str, Any]:
            """
            Fail-closed same-run fixed-oracle consistency gate (fixes S2-R7 P0-6):
            Compare already-purchased Stage C independent `C0_full_history` traces against fresh
            Stage D Full `S0_anchor_v3` traces on EVERY overlapping task BEFORE screen evaluation!
            """
            checked: List[str] = []
            sc_mismatches: List[str] = []
            for tid in target_tids:
                if tid not in stage_c_icold_c0_traces:
                    if require_all_present:
                        raise RuntimeError(
                            f"FIXED-ORACLE CHECK INCOMPLETE: overlapping anchor task {tid!r} missing from Stage C I_cold C0 traces."
                        )
                    continue
                live_rec = done_d_full.get((tid, 0))
                if live_rec is None or live_rec.get("label_source") != "fresh_path_d":
                    if require_all_present:
                        raise RuntimeError(
                            f"FIXED-ORACLE CHECK INCOMPLETE: fresh Stage D Full S0 trace missing for {tid!r}."
                        )
                    continue
                checked.append(tid)
                c0_tr = stage_c_icold_c0_traces[tid]
                if (
                    int(c0_tr["tgc_pass"]) != int(live_rec["tgc_pass"])
                    or list(c0_tr["prompt_token_hashes"]) != list(live_rec["prompt_token_hashes"])
                    or list(c0_tr["completion_token_hashes"]) != list(live_rec["completion_token_hashes"])
                ):
                    sc_mismatches.append(tid)
            if sc_mismatches:
                raise RuntimeError(
                    f"FIXED-ORACLE CONTRADICTION: Stage C independent C0_full_history != Stage D fresh Full S0_anchor_v3 "
                    f"on overlapping task(s) {sc_mismatches}; refusing screen evaluation."
                )
            return {
                "checked_task_ids": checked,
                "mismatches": sc_mismatches,
                "all_matched": True,
            }

        # Step D1: 6 genuinely fresh S0_anchor_v3 cells on anchor family (`df61dc5` x {P1, Full})!
        # ALL Stage D S0-S3 labels are executed 100% fresh inside this run (ZERO historical label reuse!).
        anchor_fam = PATH_D_ANCHOR_FAMILY if pool_backend == "appworld" else screen_fams[0]
        anchor_tasks = tuple(by_fam[anchor_fam])
        can_check_anchor = all(t.task_id in c0_ref_full and t.task_id in c0_ref_p1 for t in anchor_tasks)
        if pool_backend == "appworld" and not can_check_anchor:
            raise RuntimeError(
                f"PATH D REFUSED: preregistered 6-cell historical diagnostic comparison on {anchor_fam!r} "
                f"is mandatory on real AppWorld, but pinned Phase-1b C0 records were missing."
            )
        anchor_details: Dict[str, Any] = {
            "anchor_family": anchor_fam,
            "historical_label_reuse_enabled": False,
            "all_labels_fresh_this_run": True,
            "historical_comparison_role": "informational_diagnostic_only_no_label_import",
            "reference_available": can_check_anchor,
            "historical_full_jsonl_sha256": hist_full_sha,
            "historical_p1_jsonl_sha256": hist_p1_sha,
            "fresh_anchor_cells_executed": 0,
            "anchor_p1_elapsed_s": 0.0,
            "anchor_full_elapsed_s": 0.0,
            "same_run_stage_c_c0_vs_stage_d_s0": None,
        }
        client.verify_flush_with_sentinel(tok)
        anchor_p1_s, anchor_p1_durs = _exec_cells_fresh(
            anchor_tasks, (0,), s_p1_h, "p1", "anchor_p1", ckpt_d_p1, done_d_p1
        )
        anchor_full_s, anchor_full_durs = _exec_cells_fresh(
            anchor_tasks, (0,), s_full_h, "full", "anchor_full", ckpt_d_full, done_d_full
        )
        anchor_details["fresh_anchor_cells_executed"] = 2 * len(anchor_tasks)
        anchor_details["anchor_p1_elapsed_s"] = round(anchor_p1_s, 2)
        anchor_details["anchor_full_elapsed_s"] = round(anchor_full_s, 2)
        # Mandatory same-run cross-check (S2-R7 P0-6) BEFORE screen evaluation!
        sc_sd_anchor = _verify_same_run_stage_c_c0_vs_stage_d_s0(
            [td.task_id for td in anchor_tasks],
            require_all_present=(pool_backend == "appworld"),
        )
        anchor_details["same_run_stage_c_c0_vs_stage_d_s0"] = sc_sd_anchor
        if can_check_anchor:
            mismatches: List[str] = []
            for td in anchor_tasks:
                for kind, ref_map, live_map in (("p1", c0_ref_p1, done_d_p1), ("full", c0_ref_full, done_d_full)):
                    r_ref = ref_map[td.task_id]
                    r_new = live_map[(td.task_id, 0)]
                    if (
                        r_ref["tgc_pass"] != r_new["tgc_pass"]
                        or r_ref["prompt_token_hashes"] != r_new["prompt_token_hashes"]
                        or r_ref["completion_token_hashes"] != r_new["completion_token_hashes"]
                    ):
                        mismatches.append(f"{kind}:{td.task_id}")
            # Informational comparison of Stage C I_cold C0 traces against historical C0 (no label reuse!)
            sc_extra_hist_mismatches: List[str] = []
            for tid_c, tr_c0 in sorted(stage_c_icold_c0_traces.items()):
                if tid_c in c0_ref_full:
                    r_ref_c = c0_ref_full[tid_c]
                    if (
                        int(r_ref_c["tgc_pass"]) != int(tr_c0["tgc_pass"])
                        or list(r_ref_c["prompt_token_hashes"]) != list(tr_c0["prompt_token_hashes"])
                        or list(r_ref_c["completion_token_hashes"]) != list(tr_c0["completion_token_hashes"])
                    ):
                        sc_extra_hist_mismatches.append(f"stage_c_full:{tid_c}")
            anchor_reproduced_diag = (len(mismatches) == 0) and (len(sc_extra_hist_mismatches) == 0)
            anchor_details["mismatches"] = mismatches
            anchor_details["stage_c_vs_historical_c0_mismatches"] = sc_extra_hist_mismatches
            anchor_details["reproduced_exact"] = anchor_reproduced_diag
            print(
                f"[path_d] Fresh 6-cell anchor S0 diagnostic on {anchor_fam}: hist_exact={anchor_reproduced_diag}, "
                f"same_run_c0_vs_s0={sc_sd_anchor['checked_task_ids']}, mismatches={mismatches}, "
                f"stage_c_hist_mismatches={sc_extra_hist_mismatches} (all Stage D S0-S3 run 100% fresh)",
                flush=True,
            )

        # Step D2: 100% FRESH 6-family screen across all 4 scaffolds (S0-S3); zero historical label import!
        screen_tasks = tuple(td for fam in screen_fams for td in by_fam[fam])
        cands_for_anchor_fam = (1, 2, 3)  # S0 on anchor_fam just ran fresh in Step D1 above
        cands_for_non_anchor = (0, 1, 2, 3)

        non_anchor_screen_tasks = tuple(td for td in screen_tasks if td.family_id != anchor_fam)
        anchor_screen_tasks = tuple(td for td in screen_tasks if td.family_id == anchor_fam)

        client.verify_flush_with_sentinel(tok)
        p1_s1, p1_durs1 = _exec_cells_fresh(
            anchor_screen_tasks, cands_for_anchor_fam, s_p1_h, "p1", "scr_a_p1", ckpt_d_p1, done_d_p1
        )
        p1_s2, p1_durs2 = _exec_cells_fresh(
            non_anchor_screen_tasks, cands_for_non_anchor, s_p1_h, "p1", "scr_n_p1", ckpt_d_p1, done_d_p1
        )
        full_s1, full_durs1 = _exec_cells_fresh(
            anchor_screen_tasks, cands_for_anchor_fam, s_full_h, "full", "scr_a_full", ckpt_d_full, done_d_full
        )
        full_s2, full_durs2 = _exec_cells_fresh(
            non_anchor_screen_tasks, cands_for_non_anchor, s_full_h, "full", "scr_n_full", ckpt_d_full, done_d_full
        )
        p1_screen_s = p1_s1 + p1_s2
        full_screen_s = full_s1 + full_s2
        fresh_p1_durs = list(anchor_p1_durs) + p1_durs1 + p1_durs2
        fresh_full_durs = list(anchor_full_durs) + full_durs1 + full_durs2
        # Cross-check ALL overlapping fresh Stage D Full S0 cells against Stage C I_cold C0 traces!
        sc_sd_screen = _verify_same_run_stage_c_c0_vs_stage_d_s0(
            [td.task_id for td in screen_tasks],
            require_all_present=False,
        )
        if sc_sd_screen["checked_task_ids"]:
            merged_ids = sorted(
                set(anchor_details["same_run_stage_c_c0_vs_stage_d_s0"]["checked_task_ids"])
                | set(sc_sd_screen["checked_task_ids"])
            )
            anchor_details["same_run_stage_c_c0_vs_stage_d_s0"]["checked_task_ids"] = merged_ids

        def _evaluate_block_matrix(fams_done: Sequence[str]) -> Dict[str, Any]:
            t_list = [td for fam in fams_done for td in by_fam[fam]]
            for td in t_list:
                for c in range(4):
                    if done_d_full[(td.task_id, c)].get("label_source") != "fresh_path_d":
                        raise RuntimeError(f"Non-fresh Full label found for ({td.task_id}, {c}); forbidden in Path D.")
                    if done_d_p1[(td.task_id, c)].get("label_source") != "fresh_path_d":
                        raise RuntimeError(f"Non-fresh P1 label found for ({td.task_id}, {c}); forbidden in Path D.")
            fg = [[int(done_d_full[(td.task_id, c)]["tgc_pass"]) for c in range(4)] for td in t_list]
            pg = [[int(done_d_p1[(td.task_id, c)]["tgc_pass"]) for c in range(4)] for td in t_list]
            f_tots = [sum(fg[i][c] for i in range(len(t_list))) for c in range(4)]
            p_tots = [sum(pg[i][c] for i in range(len(t_list))) for c in range(4)]
            disagree_fams = sorted({t_list[i].family_id for i in range(len(t_list)) if len(set(fg[i])) > 1})
            diag = ProxyFallbackTracker().evaluate_and_record(pg, fg, PATH_D_TIE_RANKS)
            sorted_tots = sorted(f_tots, reverse=True)
            err_on_dis = diag.proxy_margin_error_rate_on_disagreements
            gate_passed = (
                len(disagree_fams) >= 3
                and diag.all_candidates_agree_frac <= 0.85
                and (err_on_dis is not None and err_on_dis <= 0.50)
            )
            return {
                "families": list(fams_done),
                "num_tasks": len(t_list),
                "task_ids": [td.task_id for td in t_list],
                "full_tgc_totals": dict(zip([h.name for h in s_full_h], f_tots)),
                "p1_tgc_totals": dict(zip([h.name for h in s_p1_h], p_tots)),
                "true_winner": s_full_h[exact_winner(f_tots, PATH_D_TIE_RANKS)].name,
                "p1_winner": s_p1_h[exact_winner(p_tots, PATH_D_TIE_RANKS)].name,
                "top_two_margin": sorted_tots[0] - sorted_tots[1],
                "disagreeing_families": disagree_fams,
                "disagreeing_family_count": len(disagree_fams),
                "p1_diagnostics": {
                    "all_candidates_agree_frac": diag.all_candidates_agree_frac,
                    "total_disagreement_pairs": diag.total_disagreement_pairs,
                    "proxy_margin_error_rate_on_disagreements": err_on_dis,
                    "proxy_margin_error_rate_on_full_tie_rows": diag.proxy_margin_error_rate_on_full_tie_rows,
                    "cheap_winner_matches_full_winner": diag.cheap_winner_matches_full_winner,
                    "decision": diag.decision,
                },
                "screen_gate_passed": gate_passed,
                "full_tgc_matrix": fg,
                "p1_tgc_matrix": pg,
            }

        screen_eval = _evaluate_block_matrix(screen_fams)
        screen_timing_obj = {
            "p1_elapsed_s_excluding_anchors": round(p1_screen_s, 2),
            "p1_new_cells_excluding_anchors": len(p1_durs1) + len(p1_durs2),
            "p1_total_elapsed_s_including_anchors": round(p1_screen_s + anchor_p1_s, 2),
            "p1_total_fresh_cells_including_anchors": len(anchor_p1_durs) + len(p1_durs1) + len(p1_durs2),
            "full_elapsed_s_excluding_anchors": round(full_screen_s, 2),
            "full_new_cells_excluding_anchors": len(full_durs1) + len(full_durs2),
            "full_total_elapsed_s_including_anchors": round(full_screen_s + anchor_full_s, 2),
            "full_total_fresh_cells_including_anchors": len(anchor_full_durs) + len(full_durs1) + len(full_durs2),
            "historical_labels_reused": 0,
        }
        # PERSIST SCREEN DECISION IMMEDIATELY BEFORE ANY EXPANSION (P0-8)!
        _write_json(
            out_dir / "stage_d_screen_decision.json",
            {
                "config_sha256": config_sha,
                "anchor_reproduction": anchor_details,
                "screen_6fam_timing": screen_timing_obj,
                "screen_6fam_eval": {k: v for k, v in screen_eval.items() if not k.endswith("_matrix")},
            },
        )
        print(
            f"[path_d] Stage D 6-family 100%-fresh screen PERSISTED: Full={screen_eval['full_tgc_totals']}, "
            f"P1={screen_eval['p1_tgc_totals']}, disagree_fams={screen_eval['disagreeing_family_count']}, "
            f"GATE_PASSED={screen_eval['screen_gate_passed']}",
            flush=True,
        )

        # Step D3: Conservative standalone-wave gated intact-family expansion (100% fresh S0-S3)!
        committed_fams: List[str] = list(screen_fams)
        aborted_partial_family: Optional[str] = None
        expanded_timing_by_fam: Dict[str, Dict[str, float]] = {}
        expansion_stop_reason = "screen_gate_failed" if not screen_eval["screen_gate_passed"] else "completed_all_families"
        stage_e_reserve_s = 15.0 * 60.0
        exp_cands = (0, 1, 2, 3)
        est_standalone_fam_s = _estimate_standalone_family_seconds(
            fresh_p1_durs, fresh_full_durs, len(exp_cands), num_workers
        )

        if screen_eval["screen_gate_passed"]:
            for next_fam in expand_fams:
                rem = _remaining_s()
                if rem < stage_e_reserve_s + est_standalone_fam_s:
                    expansion_stop_reason = (
                        f"conservative_budget_reserve_rem_{round(rem,1)}s_est_{round(est_standalone_fam_s,1)}s"
                    )
                    print(f"[path_d] Stopping expansion before {next_fam}: {expansion_stop_reason}", flush=True)
                    break
                fam_tasks = tuple(by_fam[next_fam])
                try:
                    t_fp1, d_fp1 = _exec_cells_fresh(
                        fam_tasks, exp_cands, s_p1_h, "p1", f"exp_{next_fam}_p1", ckpt_d_p1, done_d_p1
                    )
                    t_ff, d_ff = _exec_cells_fresh(
                        fam_tasks, exp_cands, s_full_h, "full", f"exp_{next_fam}_full", ckpt_d_full, done_d_full
                    )
                    sc_exp = _verify_same_run_stage_c_c0_vs_stage_d_s0(
                        [td.task_id for td in fam_tasks], require_all_present=False
                    )
                    if sc_exp["checked_task_ids"]:
                        merged_ids = sorted(
                            set(anchor_details["same_run_stage_c_c0_vs_stage_d_s0"]["checked_task_ids"])
                            | set(sc_exp["checked_task_ids"])
                        )
                        anchor_details["same_run_stage_c_c0_vs_stage_d_s0"]["checked_task_ids"] = merged_ids
                except AllocationDeadlineReached as exc:
                    # Belt-and-suspenders: verify any completed overlapping Full S0 traces before truncating!
                    _verify_same_run_stage_c_c0_vs_stage_d_s0(
                        [td.task_id for td in fam_tasks], require_all_present=False
                    )
                    aborted_partial_family = next_fam
                    expansion_stop_reason = f"deadline_hit_mid_family_{next_fam}: {exc}"
                    print(f"[path_d] Aborted incomplete family {next_fam} (NOT committed): {exc}", flush=True)
                    break
                fresh_p1_durs.extend(d_fp1)
                fresh_full_durs.extend(d_ff)
                est_standalone_fam_s = max(
                    est_standalone_fam_s * 0.5 + (t_fp1 + t_ff) * 0.65,
                    _estimate_standalone_family_seconds(fresh_p1_durs, fresh_full_durs, len(exp_cands), num_workers),
                )
                expanded_timing_by_fam[next_fam] = {
                    "p1_s": round(t_fp1, 3),
                    "full_s": round(t_ff, 3),
                    "p1_mean_cell_s": round(sum(d_fp1) / max(1, len(d_fp1)), 3),
                    "full_mean_cell_s": round(sum(d_ff) / max(1, len(d_ff)), 3),
                }
                committed_fams.append(next_fam)
                print(
                    f"[path_d] Committed intact family {next_fam} ({len(committed_fams)}/{len(ranked_fams)}) "
                    f"in {t_fp1 + t_ff:.1f}s (next est={est_standalone_fam_s:.1f}s)",
                    flush=True,
                )

        final_d_eval = _evaluate_block_matrix(committed_fams)
        stage_d = {
            "elapsed_s": round(time.monotonic() - t_d, 2),
            "anchor_reproduction": anchor_details,
            "screen_6fam_timing": screen_timing_obj,
            "screen_6fam_eval": {k: v for k, v in screen_eval.items() if not k.endswith("_matrix")},
            "expansion_stop_reason": expansion_stop_reason,
            "aborted_partial_family": aborted_partial_family,
            "committed_families_count": len(committed_fams),
            "expanded_timing_by_fam": expanded_timing_by_fam,
            "final_eval": final_d_eval,
            "offline_replay_note": "Run locally offline after container exit (zero H100 seconds spent on CPU replay).",
        }
        _write_json(out_dir / "stage_d_scaffold_screen.json", stage_d)

        # =====================================================================
        # STAGE E: Strictly Disjoint Calibrated Live Purchase-Unit Smoke Test
        # =====================================================================
        stage_e: Dict[str, Any]
        rem_e = _remaining_s()
        if not screen_eval["screen_gate_passed"]:
            stage_e = {"status": "not_measured", "reason": "stage_d_screen_gate_failed"}
        elif rem_e < 10.0 * 60.0 and deadline_mono is not None:
            stage_e = {
                "status": "not_measured",
                "reason": f"insufficient_allocation_budget_remaining_{round(rem_e,1)}s",
            }
        else:
            print("[path_d] === Stage E: Live Purchase-Unit Audit Plumbing Smoke Test ===", flush=True)
            t_e = time.monotonic()
            smoke_tasks = tuple(screen_tasks)
            ref_outcomes = {
                (i, c): int(screen_eval["full_tgc_matrix"][i][c])
                for i in range(len(smoke_tasks))
                for c in range(4)
            }
            # Strictly disjoint calibration (P0-9): fit BOTH transition AND cost model ONLY from disjoint
            # expanded families; if zero expanded families exist, pass model=None with fixed_lazy_row!
            disjoint_fams = committed_fams[len(screen_fams) :]
            if disjoint_fams:
                cal_eval = _evaluate_block_matrix(disjoint_fams)
                cal_source = f"strictly_disjoint_expanded_{len(disjoint_fams)}_families"
                smoke_policy_arm = "prospective"
                tm = fit_transition_model_from_dev(cal_eval["p1_tgc_matrix"], cal_eval["full_tgc_matrix"])
                dis_p1_cell_ms = 1000.0 * (
                    sum(expanded_timing_by_fam[f]["p1_mean_cell_s"] for f in disjoint_fams) / len(disjoint_fams)
                )
                dis_full_cell_ms = 1000.0 * (
                    sum(expanded_timing_by_fam[f]["full_mean_cell_s"] for f in disjoint_fams) / len(disjoint_fams)
                )
                cm = ServingCostModel(
                    p1_proxy_ms_per_task=max(100.0, dis_p1_cell_ms * 4.0 / max(1, num_workers)),
                    cold_task_setup_ms=2700.0,
                    private_reset_ms=2700.0,
                    marginal_cell_ms=max(100.0, dis_full_cell_ms),
                    wave_barrier_ms=250.0,
                    batch_concurrency_factor=float(max(1, num_workers)),
                )
                sel: Optional[ProspectiveSelectorModel] = ProspectiveSelectorModel(transition_model=tm, cost_model=cm)
            else:
                cal_source = "none_fixed_lazy_row_no_target_model"
                smoke_policy_arm = "fixed_lazy_row"
                sel = None

            stage_e = run_stage_e_live_smoke(
                smoke_tasks=smoke_tasks,
                ref_outcomes=ref_outcomes,
                cal_source=cal_source,
                smoke_policy_arm=smoke_policy_arm,
                sel=sel,
                pool=pool,
                tok=tok,
                client=client,
                regime=regime,
                s_full_h=s_full_h,
                s_p1_h=s_p1_h,
                step_timeout_s=step_timeout_s,
                task_timeout_s=min(task_timeout_s, max(30.0, _remaining_s() - 30.0)),
                out_dir=out_dir,
                config_sha=config_sha,
                expected_digest_kind=expected_digest_kind,
            )
        if stage_e.get("status") == "not_measured":
            _finalize_and_validate_stage_e(stage_e, out_dir)

    summary = {
        "mode": "path_d_pilot",
        "elapsed_s": round(time.monotonic() - t_pilot, 2),
        "provenance": provenance,
        "stage_b": stage_b,
        "stage_c_pooled": stage_c["pooled"],
        "stage_d_screen_6fam": stage_d["screen_6fam_eval"],
        "stage_d_committed_families": stage_d["committed_families_count"],
        "stage_d_aborted_partial_family": stage_d["aborted_partial_family"],
        "stage_d_expansion_stop_reason": stage_d["expansion_stop_reason"],
        "stage_e": stage_e,
        "telemetry": client.telemetry_snapshot().__dict__,
    }
    _write_json(out_dir / "path_d_summary.json", summary)
    print("\n=== PATH D PILOT SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_stage_e_live_smoke(
    *,
    smoke_tasks: Tuple[TaskDescriptor, ...],
    ref_outcomes: Mapping[Tuple[int, int], int],
    cal_source: str,
    smoke_policy_arm: str,
    sel: Optional[ProspectiveSelectorModel],
    pool: IsolatedAppWorldPool,
    tok: ChatTemplateTokenizer,
    client: SGLangHTTPClient,
    regime: str,
    s_full_h: Tuple[HarnessConfig, ...],
    s_p1_h: Tuple[HarnessConfig, ...],
    step_timeout_s: float,
    task_timeout_s: float,
    out_dir: pathlib.Path,
    config_sha: str,
    expected_digest_kind: str,
    cohort_id: str = "dev_path_d_smoke_blk1",
    b_cells: int = PATH_D_B_CELLS,
    delta: float = 0.05,
    tie_ranks: Tuple[int, ...] = PATH_D_TIE_RANKS,
    selector_seed_stage0: int = PATH_D_SELECTOR_SEED,
    selector_seed_stage1: int = PATH_D_SELECTOR_SEED + 1,
    audit_seed: int = PATH_D_AUDIT_SEED,
    p1_halting_gated: bool = False,
    enable_p1_continuation: bool = False,
) -> Dict[str, Any]:
    """
    Execute Stage E live purchase-unit smoke test and ALWAYS persist `stage_e_live_audit_smoke.json`
    (and `stage_e_ordered_reveal_ledger.json`) — even when `run_sealed_cohort_policy(..., evaluate_reference=True)`
    raises on a Regime-A reference contradiction before returning (fixes S2-R19 P0-4)!
    """
    t_e = time.monotonic()
    flush_proof_e = client.verify_flush_with_sentinel(tok)
    backend = SGLangAppWorldBackend(
        pool=pool,
        tokenizer=tok,
        llm_client=client,
        regime=regime,
        full_harnesses=s_full_h,
        p1_harnesses=s_p1_h,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        checkpoint_path=out_dir / "stage_e_live_audit_cells.jsonl",
        reveal_ledger_path=out_dir / "stage_e_ordered_reveal_ledger.json",
        failed_wave_work_path=out_dir / "stage_e_failed_wave_physical_work.jsonl",
        config_sha256=config_sha,
        expected_digest_kind=expected_digest_kind,
        reference_outcomes=dict(ref_outcomes),
        p1_halting_gated=p1_halting_gated,
        enable_p1_continuation=enable_p1_continuation,
    )
    rev_path_e = out_dir / "stage_e_ordered_reveal_ledger.json"
    chk_path_e = out_dir / "stage_e_live_audit_cells.jsonl"
    try:
        rec = run_sealed_cohort_policy(
            cohort_id=cohort_id,
            tasks=smoke_tasks,
            M=len(s_full_h),
            tie_ranks=tie_ranks,
            regime=regime,
            policy_arm=smoke_policy_arm,
            backend=backend,
            model=sel,
            harness_roster_sha256=compute_harness_roster_sha256(s_full_h),
            delta=delta,
            b_cells=b_cells,
            selector_seed_stage0=selector_seed_stage0,
            selector_seed_stage1=selector_seed_stage1,
            audit_seed_provider=lambda _route: audit_seed,
            evaluate_reference=True,
        )
        # Single authoritative disk-first exit verification (fixes S2-R33 P0-6):
        # Select the disk commit record FIRST, verify its committed checkpoint prefix where applicable,
        # and derive reveal waves AND reference agreement STRICTLY from those exact disk waves!
        # An absent commit record CANNOT establish a measured run (never recreate from memory!);
        # an indeterminate commit record or corrupt checkpoint prefix preserves both files untouched!
        disk_state_ok, disk_commit_ok, disk_err_ok = inspect_stage_e_reveal_commit_record_disk(rev_path_e)
        if disk_state_ok == "indeterminate":
            raise RuntimeError(
                f"Stage E authoritative commit record at {rev_path_e} is indeterminate/unreadable: {disk_err_ok}"
            )
        if disk_state_ok != "valid" or disk_commit_ok is None:
            raise RuntimeError(
                f"Stage E authoritative commit record at {rev_path_e} is absent after audit; "
                f"refusing to fabricate a disk commit from memory or mark run measured."
            )
        if int(disk_commit_ok.get("committed_checkpoint_bytes", 0)) > 0:
            verify_committed_stage_e_checkpoint_prefix(chk_path_e, disk_commit_ok)
        reveal_ledger = [list(w) for w in disk_commit_ok["waves"]]
        if not reveal_ledger:
            raise RuntimeError(
                "Stage E invariant violation: authoritative disk ordered_reveal_ledger is empty after measured audit."
            )
        # Reconcile authoritative disk wave/cell/task/P1 counts against returned cohort receipt
        # BEFORE declaring a measured run (fixes S2-R34 P0-7)!
        disk_cells_ok = [(int(item[0]), int(item[1])) for w in reveal_ledger for item in w]
        disk_tasks_ok = {i for i, _c in disk_cells_ok}
        disk_p1_ok = bool(disk_commit_ok.get("p1_committed"))
        rec_p1_ok = rec.p1_matrix_sha256 is not None
        if len(disk_cells_ok) != len(set(disk_cells_ok)):
            raise RuntimeError(
                "Stage E invariant violation: duplicate reveal coordinates in authoritative disk ledger."
            )
        if (
            len(reveal_ledger) != int(rec.paid_waves)
            or len(disk_cells_ok) != int(rec.paid_cells)
            or len(disk_tasks_ok) != int(rec.paid_tasks)
            or disk_p1_ok != rec_p1_ok
        ):
            raise RuntimeError(
                f"Stage E authoritative disk commit disagrees with returned cohort receipt: "
                f"disk=(waves={len(reveal_ledger)}, cells={len(disk_cells_ok)}, tasks={len(disk_tasks_ok)}, "
                f"p1_committed={disk_p1_ok}) vs receipt=(paid_waves={rec.paid_waves}, "
                f"paid_cells={rec.paid_cells}, paid_tasks={rec.paid_tasks}, p1_executed={rec_p1_ok})."
            )
        cell_ref_agree = compute_revealed_cell_reference_agreement_from_waves(reveal_ledger, ref_outcomes)
        if cell_ref_agree.get("available") is not True or int(cell_ref_agree.get("revealed_cells_checked", -1)) != int(
            rec.paid_cells
        ):
            raise RuntimeError(
                f"Stage E revealed-cell reference agreement does not cover returned receipt "
                f"(checked={cell_ref_agree.get('revealed_cells_checked')!r}, paid_cells={rec.paid_cells!r}, "
                f"available={cell_ref_agree.get('available')!r})."
            )
    except BaseException as exc:
        try:
            res_diag = backend.residency_diagnostics()
        except Exception:
            res_diag = {}
        try:
            failed_wave_work = list(backend.failed_wave_physical_work())
        except Exception:
            failed_wave_work = []
        # Single authoritative disk-commit rule on error exit (fixes S2-R32 P0-5/P0-6, S2-R33 P0-6, & S2-R34 P0-7):
        #   - Inspect disk commit record FIRST and verify its committed checkpoint prefix where applicable!
        #   - Derive `reveal_ledger` AND `cell_ref_agree` STRICTLY from that exact verified disk record!
        #   - If disk is `"indeterminate"` (or checkpoint prefix verification fails): preserve BOTH files
        #     UNTOUCHED on disk and report validation as unknown (`available=False, all_matched=None`)!
        #   - If disk is `"absent"`: do NOT fabricate a disk commit from in-memory state!
        disk_state_err, disk_commit_err, disk_indet_err = inspect_stage_e_reveal_commit_record_disk(rev_path_e)
        if disk_state_err == "valid" and disk_commit_err is not None:
            if int(disk_commit_err.get("committed_checkpoint_bytes", 0)) > 0:
                try:
                    verify_committed_stage_e_checkpoint_prefix(chk_path_e, disk_commit_err)
                except Exception as pfx_exc:
                    disk_state_err = "indeterminate"
                    disk_commit_err = None
                    disk_indet_err = f"{type(pfx_exc).__name__}: {pfx_exc}"
        if disk_state_err == "valid" and disk_commit_err is not None:
            commit_rec_err = disk_commit_err
            reveal_ledger = [list(w) for w in disk_commit_err["waves"]]
            cell_ref_agree = compute_revealed_cell_reference_agreement_from_waves(reveal_ledger, ref_outcomes)
        elif disk_state_err == "absent":
            commit_rec_err = {
                "schema_version": "stage_e_reveal_commit_v2",
                "waves": [],
                "committed_wave_count": 0,
                "p1_committed": False,
                "committed_checkpoint_bytes": 0,
                "committed_checkpoint_sha256": None,
            }
            reveal_ledger = []
            cell_ref_agree = compute_revealed_cell_reference_agreement_from_waves([], ref_outcomes)
        else:
            # `"indeterminate"`: leave BOTH `rev_path_e` and `chk_path_e` untouched on disk!
            commit_rec_err = {}
            reveal_ledger = []
            cell_ref_agree = {
                "available": False,
                "revealed_cells_checked": 0,
                "revealed_cells_matched": 0,
                "mismatched_cells": 0,
                "all_matched": None,
                "indeterminate_disk_error": disk_indet_err,
            }

        revealed_contradiction = (
            isinstance(cell_ref_agree, dict)
            and cell_ref_agree.get("available") is True
            and cell_ref_agree.get("all_matched") is False
        )
        exc_l = str(exc).lower()
        runner_ref_contradiction = ("contradict" in exc_l) and (
            "reference" in exc_l or "oracle" in exc_l or "regime a" in exc_l or "regime-a" in exc_l
        )
        is_oracle_contradiction = bool(revealed_contradiction or runner_ref_contradiction)
        fail_status = "oracle_contradiction_failed" if is_oracle_contradiction else "execution_failed"
        same_oracle_passed = (
            False
            if is_oracle_contradiction
            else (
                cell_ref_agree.get("all_matched")
                if (isinstance(cell_ref_agree, dict) and cell_ref_agree.get("available") is True)
                else None
            )
        )

        def _serialize_worker_id(wid: Any) -> Dict[str, Any]:
            if type(wid) is int:
                return {"kind": "branch_job", "job_id": wid}
            if isinstance(wid, (tuple, list)) and len(wid) == 2:
                if type(wid[0]) is int and type(wid[1]) is int:
                    return {"kind": "cell", "task_index": wid[0], "candidate": wid[1]}
                if type(wid[0]) is str and type(wid[1]) is int:
                    return {"kind": "stage_d_cell", "task_id": wid[0], "candidate": wid[1]}
            return {"kind": "other", "id": str(wid)}

        raw_unacc_e = getattr(exc, "unaccounted_started_workers", ()) or ()
        unacc_workers_e = [_serialize_worker_id(x) for x in raw_unacc_e]
        p1_committed_err = (
            bool(disk_commit_err.get("p1_committed"))
            if (disk_state_err == "valid" and disk_commit_err is not None)
            else (None if disk_state_err == "indeterminate" else bool(res_diag.get("p1_committed", False)))
        )
        p1_executed_err = (
            True
            if p1_committed_err is True
            else (None if disk_state_err == "indeterminate" else res_diag.get("p1_executed"))
        )
        stage_e_err: Dict[str, Any] = {
            "status": fail_status,
            "scope_note": "Live end-to-end purchase-unit plumbing smoke test on predeclared screened block (not a blind held-out prediction).",
            "elapsed_s": round(time.monotonic() - t_e, 2),
            "flush_sentinel_proof": flush_proof_e,
            "calibration_source": cal_source,
            "cohort_id": cohort_id,
            "policy_arm": smoke_policy_arm,
            "same_oracle_revealed_cell_validation_passed": same_oracle_passed,
            "revealed_cell_reference_agreement": cell_ref_agree,
            "runner_exception": f"{type(exc).__name__}: {exc}",
            "p1_executed": p1_executed_err,
            "p1_committed": p1_committed_err,
            "post_p1_watermark_probe_succeeded": res_diag.get("post_p1_watermark_probe_succeeded"),
            "p1_arrival_first_touch_residency": res_diag.get("p1_arrival_first_touch_residency"),
            "post_p1_watermark_probe_residency": res_diag.get("post_p1_watermark_probe_residency"),
            "post_p1_exec_first_touch_residency": res_diag.get("post_p1_exec_first_touch_residency"),
            "direct_full_first_touch_residency": res_diag.get("direct_full_first_touch_residency"),
            "ordered_reveal_waves_count": (None if disk_state_err == "indeterminate" else len(reveal_ledger)),
            "committed_checkpoint_bytes": (
                None if disk_state_err == "indeterminate" else commit_rec_err.get("committed_checkpoint_bytes")
            ),
            "reveal_commit_disk_state": disk_state_err,
            "reveal_commit_disk_indeterminate_error": disk_indet_err,
            "unaccounted_started_workers": unacc_workers_e,
            "failed_wave_uncommitted_physical_work_count": len(failed_wave_work),
            "failed_wave_physical_work_path": (
                str(out_dir / "stage_e_failed_wave_physical_work.jsonl")
                if (failed_wave_work and (out_dir / "stage_e_failed_wave_physical_work.jsonl").is_file())
                else None
            ),
        }
        try:
            _finalize_and_validate_stage_e(stage_e_err, out_dir)
        except RuntimeError as fin_exc:
            raise fin_exc from exc
        raise

    res_diag = backend.residency_diagnostics()
    p1_cells_purchased = len(smoke_tasks) * len(s_full_h) if rec.p1_matrix_sha256 is not None else 0
    oracle_cells_matched = cell_ref_agree.get("all_matched") is True
    stage_e: Dict[str, Any] = {
        "status": ("measured" if oracle_cells_matched else "oracle_contradiction_failed"),
        "scope_note": "Live end-to-end purchase-unit plumbing smoke test on predeclared screened block (not a blind held-out prediction).",
        "elapsed_s": round(time.monotonic() - t_e, 2),
        "flush_sentinel_proof": flush_proof_e,
        "calibration_source": cal_source,
        "cohort_id": rec.cohort_id,
        "policy_arm": rec.policy_arm,
        "stage0_action": rec.stage0_action,
        "final_action": rec.final_action,
        "winner_index": rec.winner,
        "winner_name": s_full_h[rec.winner].name,
        "exact_winner_match_vs_separate_reference": rec.oracle_correct_vs_cohort_winner,
        "same_oracle_revealed_cell_validation_passed": oracle_cells_matched,
        "revealed_cell_reference_agreement": cell_ref_agree,
        "winner_reference_tgc": rec.winner_cohort_tgc,
        "p1_executed": bool(disk_commit_ok.get("p1_committed")),
        "p1_committed": bool(disk_commit_ok.get("p1_committed")),
        "post_p1_watermark_probe_succeeded": res_diag.get("post_p1_watermark_probe_succeeded"),
        "p1_cells_purchased": p1_cells_purchased,
        "full_audit_cells_purchased": rec.paid_cells,
        "total_cells_purchased_p1_plus_full": p1_cells_purchased + rec.paid_cells,
        "paid_tasks": rec.paid_tasks,
        "paid_waves": rec.paid_waves,
        "early_certificate": rec.early_certificate,
        "stage0_wall_ms": round(rec.stage0_wall_ms, 2),
        "stage1_wall_ms": round(rec.stage1_wall_ms, 2),
        "p1_wall_ms": round(rec.p1_reported_ms, 2),
        "audit_wall_ms": round(rec.execution_reported_ms, 2),
        "controller_wall_ms": round(rec.controller_wall_ms, 2),
        "p1_arrival_first_touch_residency": res_diag["p1_arrival_first_touch_residency"],
        "post_p1_watermark_probe_residency": res_diag["post_p1_watermark_probe_residency"],
        "post_p1_exec_first_touch_residency": res_diag["post_p1_exec_first_touch_residency"],
        "direct_full_first_touch_residency": res_diag["direct_full_first_touch_residency"],
        "route_commit_sha256": rec.route_commit_sha256,
        "ordered_reveal_waves_count": len(reveal_ledger),
    }
    _finalize_and_validate_stage_e(stage_e, out_dir)
    return stage_e


def _finalize_and_validate_stage_e(stage_e: Dict[str, Any], out_dir: pathlib.Path) -> None:
    """
    Persist Stage E smoke receipt and independently validate BOTH top-level AND nested
    `revealed_cell_reference_agreement` (`available is True`, strict integer counts with
    `checked > 0`, `matched == checked`, `mismatched == 0`, `all_matched is True`) BEFORE
    emitting `path_d_summary.json` (Blueprint §4 / fixes S2-R18 P0-5 & S2-R19 P0-4).
    A wrong statistical certificate with matching revealed cells (`all_matched is True`) is
    NOT an oracle contradiction!
    """
    _write_json(out_dir / "stage_e_live_audit_smoke.json", stage_e)
    st = stage_e.get("status")
    if st == "not_measured":
        return
    agree = stage_e.get("revealed_cell_reference_agreement")
    if st == "oracle_contradiction_failed":
        checked_n = agree.get("revealed_cells_checked", 0) if isinstance(agree, dict) else 0
        matched_n = agree.get("revealed_cells_matched", 0) if isinstance(agree, dict) else 0
        mismatched_n = (
            agree.get("mismatched_cells", int(checked_n) - int(matched_n))
            if isinstance(agree, dict) and type(checked_n) is int and type(matched_n) is int
            else 0
        )
        raise RuntimeError(
            f"Stage E fixed-oracle contradiction: {mismatched_n} of "
            f"{checked_n} revealed cells disagreed with same-oracle "
            f"reference outcomes (diagnostic ledger and smoke receipt preserved under {out_dir})."
        )
    if st == "measured":
        if not isinstance(agree, dict):
            raise RuntimeError(
                f"Stage E fixed-oracle validation failed: missing or non-dict revealed_cell_reference_agreement "
                f"(smoke receipt preserved under {out_dir})."
            )
        checked_raw = agree.get("revealed_cells_checked")
        matched_raw = agree.get("revealed_cells_matched")
        mismatched_raw = agree.get("mismatched_cells")
        counts_valid = (
            agree.get("available") is True
            and type(checked_raw) is int
            and type(matched_raw) is int
            and type(mismatched_raw) is int
            and checked_raw > 0
            and 0 <= matched_raw <= checked_raw
            and mismatched_raw == (checked_raw - matched_raw)
        )
        cells_all_matched = (
            counts_valid
            and agree.get("all_matched") is True
            and mismatched_raw == 0
            and matched_raw == checked_raw
            and stage_e.get("same_oracle_revealed_cell_validation_passed") is True
        )
        if not cells_all_matched:
            raise RuntimeError(
                f"Stage E fixed-oracle contradiction: revealed_cell_reference_agreement invalid or mismatched "
                f"(available={agree.get('available')!r}, checked={checked_raw!r}, matched={matched_raw!r}, "
                f"mismatched={mismatched_raw!r}, all_matched={agree.get('all_matched')!r}, "
                f"top_flag={stage_e.get('same_oracle_revealed_cell_validation_passed')!r}; "
                f"diagnostic ledger and smoke receipt preserved under {out_dir})."
            )
        if "full_audit_cells_purchased" in stage_e:
            full_cells_raw = stage_e.get("full_audit_cells_purchased")
            if type(full_cells_raw) is not int or full_cells_raw != checked_raw:
                raise RuntimeError(
                    f"Stage E measurement cardinality mismatch: full_audit_cells_purchased={full_cells_raw!r} "
                    f"!= revealed_cells_checked={checked_raw!r} (smoke receipt preserved under {out_dir})."
                )
        if "paid_waves" in stage_e and "ordered_reveal_waves_count" in stage_e:
            pw_raw = stage_e.get("paid_waves")
            rw_raw = stage_e.get("ordered_reveal_waves_count")
            if type(pw_raw) is not int or type(rw_raw) is not int or pw_raw != rw_raw:
                raise RuntimeError(
                    f"Stage E wave cardinality mismatch: paid_waves={pw_raw!r} != "
                    f"ordered_reveal_waves_count={rw_raw!r} (smoke receipt preserved under {out_dir})."
                )


def _run_phase1a_screen(
    model_dir: pathlib.Path,
    appworld_root: pathlib.Path,
    sglang_url: str,
    out_dir: pathlib.Path,
    num_workers: int,
    step_timeout_s: float,
    task_timeout_s: float,
    family_limit: int = 3,
    full_max_gen_tokens: int = 4096,
    regime: str = "A_same_oracle_deterministic",
    image_tag: str = "lmsysorg/sglang:v0.5.10.post1-cu130-runtime",
) -> Dict[str, Any]:
    from transformers import AutoTokenizer  # type: ignore

    t_start = time.monotonic()
    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cfg_vocab = int(json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"])
    tok = HuggingFaceChatTokenizerAdapter(hf_tok, MODEL_ID, PINNED_QWEN3_REVISION, vocab_size=cfg_vocab)
    client = SGLangHTTPClient(sglang_url, tokenizer=tok, request_timeout_s=step_timeout_s)
    if not client.health_check():
        raise RuntimeError(f"SGLang server unhealthy at {sglang_url}")

    tasks = load_real_appworld_tasks(appworld_root, split="dev", family_limit=family_limit)
    assert len(tasks) == 3 * family_limit
    full_h = make_v2_full_harnesses(max_steps=40, max_generation_tokens=full_max_gen_tokens)
    p1_h = make_default_p1_harnesses()
    roster_sha = compute_harness_roster_sha256(full_h)
    proto_sha = compute_prompt_protocol_sha256(full_h)
    config_sha = compute_run_config_sha256(
        mode="phase1a_screen",
        model_id=MODEL_ID,
        model_revision=PINNED_QWEN3_REVISION,
        tokenizer_id=tok.tokenizer_id,
        template_sha256=tok.template_sha256,
        full_harnesses=full_h,
        p1_harnesses=p1_h,
        regime=regime,
        image_tag=image_tag,
        num_workers=num_workers,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        b_cells=PATH_D_B_CELLS,
        delta=PATH_D_DELTA_STR,
        tie_ranks=PATH_D_TIE_RANKS,
        task_ids=[t.task_id for t in tasks],
    )

    flush_proof = client.verify_flush_with_sentinel(tok)
    with IsolatedAppWorldPool(num_workers=2, backend="appworld", appworld_data_root=appworld_root) as pool_det:
        iso_report = run_checked_isolation_and_reset_probe(
            pool_det, tasks[0].task_id, backend="appworld", appworld_root=appworld_root
        )

    with IsolatedAppWorldPool(num_workers=num_workers, backend="appworld", appworld_data_root=appworld_root) as pool:
        client.verify_flush_with_sentinel(tok)
        indep_m = run_parallel_independent_cohort(
            pool=pool,
            tasks=tasks,
            harnesses=full_h,
            tokenizer=tok,
            llm=client,
            experiment_prefix="p1a_icold",
            step_timeout_s=step_timeout_s,
            task_timeout_s=task_timeout_s,
            expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION,
        )
        client.verify_flush_with_sentinel(tok)
        fork_m = run_parallel_forked_cohort(
            pool=pool,
            tasks=tasks,
            harnesses=full_h,
            tokenizer=tok,
            llm=client,
            experiment_prefix="p1a_fcold",
            step_timeout_s=step_timeout_s,
            task_timeout_s=task_timeout_s,
            expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION,
        )
        for td in tasks:
            rep = verify_fork_equivalence(
                indep_m.summaries_by_task_id[td.task_id],
                fork_m.summaries_by_task_id[td.task_id],
                require_full_state_digest=False,
                expected_roster=full_h,
            )
            if rep.verdict != "equivalent" or rep.equivalence_scope != "canonical_appworld_db_and_transcript":
                raise SystemExit(f"PHASE 1A STOP: Fork equivalence failed on {td.task_id}: {rep}")

        client.verify_flush_with_sentinel(tok)
        p1_m = run_parallel_independent_cohort(
            pool=pool,
            tasks=tasks,
            harnesses=p1_h,
            tokenizer=tok,
            llm=client,
            experiment_prefix="p1a_p1",
            step_timeout_s=step_timeout_s,
            task_timeout_s=task_timeout_s,
            expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION,
        )

    full_grid = [
        [int(indep_m.summaries_by_task_id[td.task_id].traces[h.name].eval_result.tgc_pass) for h in full_h]
        for td in tasks
    ]
    p1_grid = [
        [int(p1_m.summaries_by_task_id[td.task_id].traces[h.name].eval_result.tgc_pass) for h in p1_h]
        for td in tasks
    ]
    p1_diag = ProxyFallbackTracker().evaluate_and_record(p1_grid, full_grid, PATH_D_TIE_RANKS)
    # ProxyFallbackTracker returns decision == "ok" when screen passes (fixed per S2-R2!)
    gate_passed = bool(
        p1_diag.decision == "ok" and flush_proof["verified_eviction"] is True and iso_report["all_passed"] is True
    )
    gate_receipt = {
        "mode": "phase1a_screen",
        "config_sha256": config_sha,
        "harness_roster_sha256": roster_sha,
        "prompt_protocol_sha256": proto_sha,
        "decision": p1_diag.decision,
        "gate_passed": gate_passed,
        "flush_sentinel_verified": flush_proof["verified_eviction"],
        "isolation_verified": iso_report["all_passed"],
    }
    _write_json(out_dir / "phase1a_gate_receipt.json", gate_receipt)
    summary = {
        "mode": "phase1a_screen",
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "config_sha256": config_sha,
        "gate_receipt": gate_receipt,
        "indep_cold": _summarize_cohort_arm(indep_m, "screen_all", "I_cold"),
        "fork_cold": _summarize_cohort_arm(fork_m, "screen_all", "F_cold"),
        "p1_cold": _summarize_cohort_arm(p1_m, "screen_all", "P1_cold"),
        "full_tgc_matrix": full_grid,
        "p1_tgc_matrix": p1_grid,
        "telemetry": client.telemetry_snapshot().__dict__,
    }
    _write_json(out_dir / "phase1a_summary.json", summary)
    return summary


def _run_phase1b_dev(
    model_dir: pathlib.Path,
    appworld_root: pathlib.Path,
    sglang_url: str,
    out_dir: pathlib.Path,
    num_workers: int,
    step_timeout_s: float,
    task_timeout_s: float,
    full_max_gen_tokens: int = 4096,
    gate_receipt_path: Optional[pathlib.Path] = None,
    amendment_id: Optional[str] = None,
    regime: str = "A_same_oracle_deterministic",
    image_tag: str = "lmsysorg/sglang:v0.5.10.post1-cu130-runtime",
) -> Dict[str, Any]:
    full_h = make_v2_full_harnesses(max_steps=40, max_generation_tokens=full_max_gen_tokens)
    p1_h = make_default_p1_harnesses()
    roster_sha = compute_harness_roster_sha256(full_h)
    proto_sha = compute_prompt_protocol_sha256(full_h)

    gate_ok = False
    if gate_receipt_path is not None and gate_receipt_path.exists():
        gr = json.loads(gate_receipt_path.read_text(encoding="utf-8"))
        gate_ok = (
            gr.get("gate_passed") is True
            and gr.get("decision") == "ok"
            and gr.get("harness_roster_sha256") == roster_sha
            and gr.get("prompt_protocol_sha256") == proto_sha
            and gr.get("flush_sentinel_verified") is True
            and gr.get("isolation_verified") is True
        )
    if not gate_ok and amendment_id != PATH_D_AMENDMENT_ID:
        raise SystemExit(
            f"PHASE 1B REFUSED: requires either a verified roster/protocol-bound passing --gate-receipt "
            f"OR explicit registered --amendment-id={PATH_D_AMENDMENT_ID!r}."
        )

    from transformers import AutoTokenizer  # type: ignore

    t_start = time.monotonic()
    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    cfg_vocab = int(json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"])
    tok = HuggingFaceChatTokenizerAdapter(hf_tok, MODEL_ID, PINNED_QWEN3_REVISION, vocab_size=cfg_vocab)
    client = SGLangHTTPClient(sglang_url, tokenizer=tok, request_timeout_s=step_timeout_s)
    if not client.health_check():
        raise RuntimeError(f"SGLang server unhealthy at {sglang_url}")

    tasks = load_real_appworld_tasks(appworld_root, split="dev")
    assert len(tasks) == 57
    config_sha = compute_run_config_sha256(
        mode="phase1b_dev",
        model_id=MODEL_ID,
        model_revision=PINNED_QWEN3_REVISION,
        tokenizer_id=tok.tokenizer_id,
        template_sha256=tok.template_sha256,
        full_harnesses=full_h,
        p1_harnesses=p1_h,
        regime=regime,
        image_tag=image_tag,
        num_workers=num_workers,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        b_cells=PATH_D_B_CELLS,
        delta=PATH_D_DELTA_STR,
        tie_ranks=PATH_D_TIE_RANKS,
        task_ids=[t.task_id for t in tasks],
        extra={"amendment_id": amendment_id},
    )

    with IsolatedAppWorldPool(num_workers=num_workers, backend="appworld", appworld_data_root=appworld_root) as pool:
        client.verify_flush_with_sentinel(tok)
        p1_m = run_parallel_independent_cohort(
            pool=pool,
            tasks=tasks,
            harnesses=p1_h,
            tokenizer=tok,
            llm=client,
            experiment_prefix="p1b_p1",
            step_timeout_s=step_timeout_s,
            task_timeout_s=task_timeout_s,
            expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION,
        )
        full_m = run_parallel_independent_cohort(
            pool=pool,
            tasks=tasks,
            harnesses=full_h,
            tokenizer=tok,
            llm=client,
            experiment_prefix="p1b_full",
            step_timeout_s=step_timeout_s,
            task_timeout_s=task_timeout_s,
            expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION,
        )

    full_grid = [
        [int(full_m.summaries_by_task_id[td.task_id].traces[h.name].eval_result.tgc_pass) for h in full_h]
        for td in tasks
    ]
    p1_grid = [
        [int(p1_m.summaries_by_task_id[td.task_id].traces[h.name].eval_result.tgc_pass) for h in p1_h]
        for td in tasks
    ]
    summary = {
        "mode": "phase1b_dev",
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "config_sha256": config_sha,
        "gate_ok": gate_ok,
        "amendment_id": amendment_id,
        "harness_roster_sha256": roster_sha,
        "p1_arm": _summarize_cohort_arm(p1_m, "dev_57", "P1"),
        "full_arm": _summarize_cohort_arm(full_m, "dev_57", "Full"),
        "full_tgc_matrix": full_grid,
        "p1_tgc_matrix": p1_grid,
        "telemetry": client.telemetry_snapshot().__dict__,
    }
    _write_json(out_dir / "phase1b_dev_summary.json", summary)
    return summary


def _run_path_e_pilot(
    *,
    model_dir: pathlib.Path,
    appworld_root: pathlib.Path,
    sglang_url: str,
    out_dir: pathlib.Path,
    num_workers: int,
    step_timeout_s: float,
    task_timeout_s: float,
    regime: str,
    image_tag: str,
    deadline_epoch: Optional[float],
    anchor_phase1b_dir: Optional[pathlib.Path],
    amendment_id: str,
    pool_backend: str = "appworld",
    use_mock_tokenizer: bool = False,
    dev_extracted_content_sha256: Optional[str] = None,
    resume_cal_dir: Optional[pathlib.Path] = None,
    enable_p1_continuation: bool = True,
    skip_stage_e1: bool = False,
    allow_cross_hardware_cal_resume: bool = False,
    resume_eval_e0_e2_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """
    Execute the precommitted `S2-R2-PATH-E` Causal Prefix-Invariant Step-K (`K=8`) Dev Pilot (`dev` ONLY):
      - Stage B: Dev-only fixture prewarm + verified `/flush_cache` + 2-phase barrier Python+DB isolation.
      - Stage D Calibration (`ranked_fams[:6]`, 18 tasks = 72 P1 + 72 Full cells):
        verifies Theorem 2(a) halting prefix invariance (`0` mismatches on halted cells), verifies `R0`
        anchor agreement vs `phase1b_dev_v3` `C0`, evaluates `ProxyFallbackTracker`, and fits
        `ProspectiveSelectorModel` strictly on `ranked_fams[:6]`.
      - Stage E Disjoint Live Evaluation (`ranked_fams[6:12]`, 18 tasks = 72 cells, ZERO overlap with cal):
        executes live `E0` (`fixed_full_no_proxy` / Full Reference Cohort), `E2` (`atomic_cell_cpps_hc`
        live Theorem 2(a) execution), and empirical-reserve-gated `E1` (`prospective`) / `E3` (`fixed_row_poll`).
    """
    t_pilot = time.monotonic()
    expected_digest_kind = APPWORLD_DB_STATE_DIGEST_VERSION if pool_backend == "appworld" else LOCAL_STATE_DIGEST_VERSION

    if use_mock_tokenizer:
        from gateaudit.harnesses import MockTestTokenizer
        tok: Any = MockTestTokenizer()
    else:
        tok = load_pinned_qwen3_tokenizer(model_dir)

    client = SGLangHTTPClient(sglang_url, tokenizer=tok, request_timeout_s=step_timeout_s)
    if not client.health_check():
        raise RuntimeError(f"SGLang server unhealthy at {sglang_url}")

    if pool_backend == "appworld":
        eff_dev_content_sha = compute_extracted_dev_content_sha256(appworld_root)
        if eff_dev_content_sha != FROZEN_PATH_E_MANIFEST["dev_extracted_content_sha256"]:
            raise SystemExit(
                f"PATH E DEV FIXTURE CONTENT SHA-256 MISMATCH: got {eff_dev_content_sha}, "
                f"expected {FROZEN_PATH_E_MANIFEST['dev_extracted_content_sha256']}."
            )
        if dev_extracted_content_sha256 is not None and dev_extracted_content_sha256 != eff_dev_content_sha:
            raise SystemExit(
                f"PATH E DEV FIXTURE CONTENT SHA-256 LAUNCHER MISMATCH: launcher={dev_extracted_content_sha256}, "
                f"disk={eff_dev_content_sha}."
            )
        all_dev = load_real_appworld_tasks(
            appworld_root,
            split="dev",
            expected_task_ids_sha256=FROZEN_PATH_E_MANIFEST["dev_task_ids_sha256"],
        )
    else:
        from gateaudit.appworld_pool import make_synthetic_appworld_split
        all_dev = make_synthetic_appworld_split("dev")
        eff_dev_content_sha = dev_extracted_content_sha256 or "local_sqlite_synthetic_dev"

    by_fam: Dict[str, List[TaskDescriptor]] = {}
    for td in all_dev:
        by_fam.setdefault(td.family_id, []).append(td)
    for fam in by_fam:
        by_fam[fam].sort(key=lambda x: x.variant_index)

    r_full_h = make_path_e_harnesses(mode="full", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
    r_p1_h = make_path_e_harnesses(mode="p1", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
    ranked_fams = rank_path_d_families(list(by_fam.keys()))

    if pool_backend == "appworld":
        if tok.template_sha256 != FROZEN_PATH_E_MANIFEST["template_sha256"]:
            raise SystemExit(
                f"PATH E TOKENIZER CHAT TEMPLATE SHA-256 MISMATCH: got {tok.template_sha256}, "
                f"expected {FROZEN_PATH_E_MANIFEST['template_sha256']}."
            )
        if anchor_phase1b_dir is None or not anchor_phase1b_dir.is_dir():
            raise SystemExit(
                f"PATH E REFUSED: --anchor-phase1b-dir is mandatory for real AppWorld Path E (got {anchor_phase1b_dir!r})."
            )
        verify_path_e_cpu_manifest(
            amendment_id=amendment_id,
            regime=regime,
            num_workers=num_workers,
            anchor_phase1b_dir=anchor_phase1b_dir,
        )
        ranked_sha = hashlib.sha256(
            json.dumps(list(ranked_fams), separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if ranked_sha != FROZEN_PATH_E_MANIFEST["dev_ranked_families_sha256"]:
            raise SystemExit(
                f"PATH E 19-FAMILY RANKED MANIFEST MISMATCH: got {ranked_sha}, "
                f"expected {FROZEN_PATH_E_MANIFEST['dev_ranked_families_sha256']}."
            )
        import appworld, transformers  # type: ignore
        if appworld.__version__ != "0.1.3.post1" or transformers.__version__ != "4.51.3":
            raise SystemExit(
                f"PATH E RUNTIME PIN MISMATCH: appworld={appworld.__version__}, transformers={transformers.__version__}."
            )
    else:
        verify_path_e_cpu_manifest(
            amendment_id=amendment_id,
            regime=regime,
            num_workers=num_workers,
            anchor_phase1b_dir=None,
        )

    existing_artifacts = (
        sorted(p.name for p in out_dir.iterdir() if p.is_file() and p.suffix in (".json", ".jsonl"))
        if out_dir.exists()
        else []
    )
    if existing_artifacts:
        raise SystemExit(
            f"PATH E REFUSED: output directory {out_dir} is not an empty attempt namespace "
            f"(found pre-existing artifacts: {existing_artifacts[:8]}). Use a unique attempt_id."
        )

    t1_prefix_map = verify_path_e_turn1_prefix_structure(all_dev, r_full_h, r_p1_h, tok)
    cal_fams = ranked_fams[:PATH_E_CAL_FAMILY_COUNT]
    eval_fams = ranked_fams[PATH_E_CAL_FAMILY_COUNT : PATH_E_CAL_FAMILY_COUNT + PATH_E_EVAL_FAMILY_COUNT]
    if not cal_fams or not eval_fams or not set(cal_fams).isdisjoint(set(eval_fams)):
        raise SystemExit(f"PATH E INVALID DISJOINT SPLIT: cal={cal_fams}, eval={eval_fams}.")
    cal_tasks = tuple(td for fam in cal_fams for td in by_fam[fam])
    eval_tasks = tuple(td for fam in eval_fams for td in by_fam[fam])

    config_sha = compute_run_config_sha256(
        mode="path_e_pilot",
        model_id=MODEL_ID,
        model_revision=PINNED_QWEN3_REVISION,
        tokenizer_id=tok.tokenizer_id,
        template_sha256=tok.template_sha256,
        full_harnesses=r_full_h,
        p1_harnesses=r_p1_h,
        regime=regime,
        image_tag=image_tag,
        num_workers=num_workers,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        b_cells=PATH_D_B_CELLS,
        delta=PATH_D_DELTA_STR,
        tie_ranks=PATH_D_TIE_RANKS,
        task_ids=[t.task_id for t in all_dev],
        extra={
            "amendment_id": amendment_id,
            "dev_extracted_content_sha256": eff_dev_content_sha,
            "cal_families": list(cal_fams),
            "eval_families": list(eval_fams),
            "p1_max_steps": PATH_E_P1_MAX_STEPS,
            "selector_seed": PATH_D_SELECTOR_SEED,
            "audit_seed": PATH_D_AUDIT_SEED,
        },
    )

    provenance = {
        "amendment_id": amendment_id,
        "config_sha256": config_sha,
        "dev_extracted_content_sha256": eff_dev_content_sha,
        "model_id": MODEL_ID,
        "model_revision": PINNED_QWEN3_REVISION,
        "tokenizer_id": tok.tokenizer_id,
        "template_sha256": tok.template_sha256,
        "parser_sha256": compute_parser_sha256(),
        "appworld_protocol_v3_sha256": APPWORLD_PROTOCOL_V3_SHA256,
        "r_full_roster_sha256": compute_harness_roster_sha256(r_full_h),
        "r_p1_roster_sha256": compute_harness_roster_sha256(r_p1_h),
        "r_prompt_protocol_sha256": compute_prompt_protocol_sha256(r_full_h),
        "num_workers": num_workers,
        "b_cells": PATH_D_B_CELLS,
        "delta": PATH_D_DELTA_STR,
        "tie_ranks": list(PATH_D_TIE_RANKS),
        "p1_max_steps": PATH_E_P1_MAX_STEPS,
        "ranked_families": list(ranked_fams),
        "cal_families": list(cal_fams),
        "eval_families": list(eval_fams),
        "turn1_prefix_structure_verified_tasks": len(t1_prefix_map),
        "enable_p1_continuation": bool(enable_p1_continuation),
        "resumed_stage_d_from": (str(resume_cal_dir) if resume_cal_dir is not None else None),
    }
    _write_json(out_dir / "path_e_provenance.json", provenance)
    print(
        f"[path_e] Frozen config_sha256={config_sha[:16]}... cal={len(cal_tasks)} tasks ({len(cal_fams)} fams), "
        f"eval={len(eval_tasks)} tasks ({len(eval_fams)} fams, disjoint=True)",
        flush=True,
    )

    deadline_mono: Optional[float] = (
        time.monotonic() + (deadline_epoch - time.time()) if deadline_epoch is not None else None
    )

    def _remaining_s() -> float:
        if deadline_mono is None:
            return 1e9
        return max(0.0, deadline_mono - time.monotonic())

    c0_ref_full: Dict[str, Dict[str, Any]] = {}
    if anchor_phase1b_dir is not None and anchor_phase1b_dir.is_dir():
        p_full = anchor_phase1b_dir / "phase1b_full_cells.jsonl"
        if p_full.is_file():
            raw_f = _load_checkpoint_map(p_full, ("task_id", "candidate"), expected_config_sha256=None)
            for (tid, cand), rec in raw_f.items():
                if cand == 0:
                    c0_ref_full[tid] = rec

    # =========================================================================
    # STAGE B: Dev-Allowlisted Prewarm + Verified Flush + 2-Phase Barrier Isolation
    # =========================================================================
    print("[path_e] === Stage B: Dev-Only Prewarm, Verified Flush & Python+DB Isolation ===", flush=True)
    t_b = time.monotonic()
    prewarm_info = (
        _prewarm_dev_allowlisted_fixtures(appworld_root, [t.task_id for t in all_dev])
        if pool_backend == "appworld"
        else {"skipped": True}
    )
    flush_proof_b = client.verify_flush_with_sentinel(tok)
    probe_task_id = PATH_D_PROBE_TASK_ID if pool_backend == "appworld" else all_dev[0].task_id
    if pool_backend == "appworld" and not any(t.task_id == probe_task_id for t in all_dev):
        raise SystemExit(f"PATH E MISSING REQUIRED PROBE TASK: {probe_task_id}")

    with IsolatedAppWorldPool(
        num_workers=num_workers,
        backend=pool_backend,
        appworld_data_root=appworld_root if pool_backend == "appworld" else None,
    ) as pool:
        iso_report = run_checked_isolation_and_reset_probe(
            pool,
            probe_task_id,
            backend=pool_backend,
            appworld_root=appworld_root if pool_backend == "appworld" else None,
        )
        stage_b = {
            "elapsed_s": round(time.monotonic() - t_b, 2),
            "prewarm": prewarm_info,
            "flush_sentinel_proof": flush_proof_b,
            "isolation_and_reset_probe": iso_report,
        }
        _write_json(out_dir / "stage_b_integrity.json", stage_b)
        print(
            f"[path_e] Stage B PASSED in {stage_b['elapsed_s']}s: flush={flush_proof_b['verified_eviction']}, "
            f"iso={iso_report['all_passed']}",
            flush=True,
        )

        # =====================================================================
        # STAGE D: Strictly Disjoint 6-Family Calibration (`ranked_fams[:6]`)
        # =====================================================================
        if resume_cal_dir is not None:
            print(
                f"[path_e] === Stage D: Resuming SHA-256-Verified Calibration from {resume_cal_dir} ===",
                flush=True,
            )
            t_d_res = time.monotonic()
            prov_prev_p = resume_cal_dir / "path_e_provenance.json"
            cal_prev_p = resume_cal_dir / "stage_d_calibration.json"
            p1_prev_p = resume_cal_dir / "stage_d_cal_p1_cells.jsonl"
            full_prev_p = resume_cal_dir / "stage_d_cal_full_cells.jsonl"
            for req_p in (prov_prev_p, cal_prev_p, p1_prev_p, full_prev_p):
                if not req_p.is_file():
                    raise RuntimeError(f"PATH E RESUME REFUSED: missing calibration artifact {req_p}")
            prov_prev = json.loads(prov_prev_p.read_text(encoding="utf-8"))
            prev_cfg_sha = str(prov_prev.get("config_sha256") or "")
            if allow_cross_hardware_cal_resume:
                for req_k in (
                    "amendment_id",
                    "dev_extracted_content_sha256",
                    "model_id",
                    "model_revision",
                    "template_sha256",
                    "parser_sha256",
                    "appworld_protocol_v3_sha256",
                    "r_full_roster_sha256",
                    "r_p1_roster_sha256",
                    "r_prompt_protocol_sha256",
                    "cal_families",
                    "eval_families",
                    "p1_max_steps",
                    "b_cells",
                    "delta",
                    "tie_ranks",
                ):
                    if prov_prev.get(req_k) != provenance.get(req_k):
                        raise RuntimeError(
                            f"PATH E CROSS-HARDWARE RESUME REFUSED: {req_k}={prov_prev.get(req_k)!r} != {provenance.get(req_k)!r}."
                        )
            elif prev_cfg_sha != config_sha:
                raise RuntimeError(
                    f"PATH E RESUME REFUSED: calibration config_sha256={prov_prev.get('config_sha256')!r} "
                    f"!= current {config_sha!r}."
                )
            raw_cal_p1_map = _load_checkpoint_map(p1_prev_p, ("task_id", "candidate"), expected_config_sha256=prev_cfg_sha)
            raw_cal_full_map = _load_checkpoint_map(full_prev_p, ("task_id", "candidate"), expected_config_sha256=prev_cfg_sha)
            if len(raw_cal_p1_map) != 4 * len(cal_tasks) or len(raw_cal_full_map) != 4 * len(cal_tasks):
                raise RuntimeError(
                    f"PATH E RESUME REFUSED: expected {4 * len(cal_tasks)} P1/Full calibration cells, got "
                    f"({len(raw_cal_p1_map)}, {len(raw_cal_full_map)})."
                )
            loaded_cal = json.loads(cal_prev_p.read_text(encoding="utf-8"))
            if loaded_cal.get("cal_families") != list(cal_fams) or int(loaded_cal.get("halting_outcome_mismatches", 1)) != 0:
                raise RuntimeError("PATH E RESUME REFUSED: calibration split mismatch or nonzero halting mismatches.")
            cal_p1_grid = [[int(x) for x in r] for r in loaded_cal["p1_tgc_matrix"]]
            cal_halted_grid = [[int(x) for x in r] for r in loaded_cal["halted_mask_matrix"]]
            cal_full_grid = [[int(x) for x in r] for r in loaded_cal["full_tgc_matrix"]]
            cal_p1_cell_s = [
                float(raw_cal_p1_map[(td.task_id, c_idx)]["controller_wall_ms"]) / 1000.0
                for td in cal_tasks
                for c_idx in range(4)
            ]
            cal_full_cell_s = [
                float(raw_cal_full_map[(td.task_id, c_idx)]["controller_wall_ms"]) / 1000.0
                for td in cal_tasks
                for c_idx in range(4)
            ]
            cal_p1_wall_s = float(loaded_cal["p1_wall_s"])
            cal_full_wall_s = float(loaded_cal["full_indep_wall_s"])
            cal_p1_totals = [sum(cal_p1_grid[i][c] for i in range(len(cal_tasks))) for c in range(4)]
            cal_full_totals = [sum(cal_full_grid[i][c] for i in range(len(cal_tasks))) for c in range(4)]
            cal_halted_totals = [sum(cal_halted_grid[i][c] for i in range(len(cal_tasks))) for c in range(4)]
            cal_diag = ProxyFallbackTracker().evaluate_and_record(cal_p1_grid, cal_full_grid, PATH_D_TIE_RANKS)
            if cal_diag.decision == "ok":
                tm = fit_transition_model_from_dev(cal_p1_grid, cal_full_grid)
                mean_p1_ms = 1000.0 * (sum(cal_p1_cell_s) / max(1, len(cal_p1_cell_s)))
                mean_full_ms = 1000.0 * (sum(cal_full_cell_s) / max(1, len(cal_full_cell_s)))
                cm = ServingCostModel(
                    p1_proxy_ms_per_task=max(100.0, mean_p1_ms * 4.0 / max(1, num_workers)),
                    cold_task_setup_ms=2700.0,
                    private_reset_ms=2700.0,
                    marginal_cell_ms=max(100.0, mean_full_ms),
                    wave_barrier_ms=250.0,
                    batch_concurrency_factor=float(max(1, num_workers)),
                )
                sel_e = ProspectiveSelectorModel(transition_model=tm, cost_model=cm)
                eval_policy_arm = "prospective"
                cal_source = f"strictly_disjoint_cal_{len(cal_fams)}_families"
            else:
                sel_e = None
                eval_policy_arm = "fixed_lazy_row"
                cal_source = f"fallback_fixed_lazy_row_{cal_diag.decision}"
            (out_dir / "stage_d_cal_p1_cells.jsonl").write_bytes(p1_prev_p.read_bytes())
            (out_dir / "stage_d_cal_full_cells.jsonl").write_bytes(full_prev_p.read_bytes())
            stage_d_cal = dict(loaded_cal)
            stage_d_cal["resumed_from_dir"] = str(resume_cal_dir)
            stage_d_cal["resume_verified_config_sha256"] = config_sha
            stage_d_cal["resume_verify_elapsed_s"] = round(time.monotonic() - t_d_res, 3)
            _write_json(out_dir / "stage_d_calibration.json", stage_d_cal)
            print(
                f"[path_e] Stage D Calibration RESUMED & VERIFIED in {stage_d_cal['resume_verify_elapsed_s']}s "
                f"(saved {loaded_cal.get('elapsed_s')}s GPU): P1={cal_p1_totals}, Full={cal_full_totals}, "
                f"halted={sum(cal_halted_totals)}/{4*len(cal_tasks)} -> {eval_policy_arm}",
                flush=True,
            )
        else:
            print(f"[path_e] === Stage D: Calibration on {len(cal_fams)} Intact Families ({len(cal_tasks)} Tasks) ===", flush=True)
            t_d = time.monotonic()
            flush_d_p1 = client.verify_flush_with_sentinel(tok)
            eff_to_d1 = min(task_timeout_s, max(30.0, _remaining_s() - 30.0))
            t_cal_p1_0 = time.monotonic()
            cal_p1_m = run_parallel_independent_cohort(
                pool=pool,
                tasks=cal_tasks,
                harnesses=r_p1_h,
                tokenizer=tok,
                llm=client,
                experiment_prefix="pe_cal_p1",
                step_timeout_s=step_timeout_s,
                task_timeout_s=eff_to_d1,
                expected_digest_kind=expected_digest_kind,
            )
            cal_p1_wall_s = time.monotonic() - t_cal_p1_0

            flush_d_full = client.verify_flush_with_sentinel(tok)
            eff_to_d2 = min(task_timeout_s, max(30.0, _remaining_s() - 30.0))
            t_cal_full_0 = time.monotonic()
            cal_full_m = run_parallel_independent_cohort(
                pool=pool,
                tasks=cal_tasks,
                harnesses=r_full_h,
                tokenizer=tok,
                llm=client,
                experiment_prefix="pe_cal_full",
                step_timeout_s=step_timeout_s,
                task_timeout_s=eff_to_d2,
                expected_digest_kind=expected_digest_kind,
            )
            cal_full_wall_s = time.monotonic() - t_cal_full_0

            cal_p1_grid = []
            cal_halted_grid = []
            cal_full_grid = []
            cal_p1_cell_s = []
            cal_full_cell_s = []
            halted_checked = 0
            halted_outcome_mismatches = 0
            halted_prefix_mismatches = 0
            r0_cal_anchor_checked = 0
            r0_cal_anchor_matched = 0

            for i_t, td in enumerate(cal_tasks):
                row_p1: List[int] = []
                row_hm: List[int] = []
                row_full: List[int] = []
                for c_idx in range(4):
                    tr_p1 = cal_p1_m.summaries_by_task_id[td.task_id].traces[r_p1_h[c_idx].name]
                    tr_full = cal_full_m.summaries_by_task_id[td.task_id].traces[r_full_h[c_idx].name]
                    raw_p1 = _require_strict_ok_binary_outcome(tr_p1, expected_digest_kind=expected_digest_kind)
                    val_full = _require_strict_ok_binary_outcome(tr_full, expected_digest_kind=expected_digest_kind)
                    is_h = int(
                        tr_p1.llm_calls_completed <= r_p1_h[c_idx].max_steps
                        and tr_p1.terminal_reason != "step_limit_reached"
                    )
                    gated_p1 = raw_p1 if is_h else 0
                    row_p1.append(gated_p1)
                    row_hm.append(is_h)
                    row_full.append(val_full)
                    cal_p1_cell_s.append(float(tr_p1.eval_result.timing.controller_wall_ms) / 1000.0)
                    cal_full_cell_s.append(float(tr_full.eval_result.timing.controller_wall_ms) / 1000.0)
                    n_k = len(tr_p1.prompt_token_hashes)
                    if (
                        list(tr_p1.prompt_token_hashes) != list(tr_full.prompt_token_hashes[:n_k])
                        or list(tr_p1.completion_token_hashes) != list(tr_full.completion_token_hashes[:n_k])
                    ):
                        halted_prefix_mismatches += 1
                    if is_h:
                        halted_checked += 1
                        if raw_p1 != val_full:
                            halted_outcome_mismatches += 1
                    _append_jsonl(
                        out_dir / "stage_d_cal_p1_cells.jsonl",
                        {
                            "candidate": c_idx,
                            "raw_tgc_pass": raw_p1,
                            "halted_at_proxy_cap": bool(is_h),
                            **_summarize_trace(tr_p1, phase="cal_p1", config_sha256=config_sha),
                            "tgc_pass": gated_p1,
                        },
                    )
                    _append_jsonl(
                        out_dir / "stage_d_cal_full_cells.jsonl",
                        {
                            "candidate": c_idx,
                            **_summarize_trace(tr_full, phase="cal_full", config_sha256=config_sha),
                        },
                    )
                if td.task_id in c0_ref_full:
                    r0_cal_anchor_checked += 1
                    if row_full[0] == int(c0_ref_full[td.task_id]["tgc_pass"]):
                        r0_cal_anchor_matched += 1
                cal_p1_grid.append(row_p1)
                cal_halted_grid.append(row_hm)
                cal_full_grid.append(row_full)

            if halted_outcome_mismatches > 0:
                raise RuntimeError(
                    f"Theorem 2(a) halting invariance violated on calibration split: {halted_outcome_mismatches} "
                    f"of {halted_checked} halted cells disagreed with Full!"
                )

            cal_p1_totals = [sum(cal_p1_grid[i][c] for i in range(len(cal_tasks))) for c in range(4)]
            cal_full_totals = [sum(cal_full_grid[i][c] for i in range(len(cal_tasks))) for c in range(4)]
            cal_halted_totals = [sum(cal_halted_grid[i][c] for i in range(len(cal_tasks))) for c in range(4)]
            cal_diag = ProxyFallbackTracker().evaluate_and_record(cal_p1_grid, cal_full_grid, PATH_D_TIE_RANKS)
            if cal_diag.decision == "ok":
                tm = fit_transition_model_from_dev(cal_p1_grid, cal_full_grid)
                mean_p1_ms = 1000.0 * (sum(cal_p1_cell_s) / max(1, len(cal_p1_cell_s)))
                mean_full_ms = 1000.0 * (sum(cal_full_cell_s) / max(1, len(cal_full_cell_s)))
                cm = ServingCostModel(
                    p1_proxy_ms_per_task=max(100.0, mean_p1_ms * 4.0 / max(1, num_workers)),
                    cold_task_setup_ms=2700.0,
                    private_reset_ms=2700.0,
                    marginal_cell_ms=max(100.0, mean_full_ms),
                    wave_barrier_ms=250.0,
                    batch_concurrency_factor=float(max(1, num_workers)),
                )
                sel_e = ProspectiveSelectorModel(transition_model=tm, cost_model=cm)
                eval_policy_arm = "prospective"
                cal_source = f"strictly_disjoint_cal_{len(cal_fams)}_families"
            else:
                sel_e = None
                eval_policy_arm = "fixed_lazy_row"
                cal_source = f"fallback_fixed_lazy_row_{cal_diag.decision}"

            stage_d_cal = {
                "elapsed_s": round(time.monotonic() - t_d, 2),
                "cal_families": list(cal_fams),
                "cal_task_count": len(cal_tasks),
                "p1_wall_s": round(cal_p1_wall_s, 3),
                "full_indep_wall_s": round(cal_full_wall_s, 3),
                "p1_tgc_totals": cal_p1_totals,
                "full_tgc_totals": cal_full_totals,
                "halted_cell_totals_by_cand": cal_halted_totals,
                "halted_fraction": round(sum(cal_halted_totals) / max(1, 4 * len(cal_tasks)), 4),
                "halting_invariance_checked_cells": halted_checked,
                "halting_outcome_mismatches": halted_outcome_mismatches,
                "halting_token_prefix_mismatches": halted_prefix_mismatches,
                "r0_vs_phase1b_c0_checked": r0_cal_anchor_checked,
                "r0_vs_phase1b_c0_matched": r0_cal_anchor_matched,
                "proxy_gate_decision": cal_diag.decision,
                "proxy_margin_error_rate_on_disagreements": (
                    round(float(cal_diag.proxy_margin_error_rate_on_disagreements), 4)
                    if cal_diag.proxy_margin_error_rate_on_disagreements is not None
                    else None
                ),
                "proxy_winner_matches_full": bool(cal_diag.cheap_winner_matches_full_winner),
                "selected_stage_e_policy_arm": eval_policy_arm,
                "flush_proofs": {"p1": flush_d_p1, "full": flush_d_full},
                "p1_arm_summary": _summarize_cohort_arm(cal_p1_m, "cal_6fam", "P1_step8"),
                "full_arm_summary": _summarize_cohort_arm(cal_full_m, "cal_6fam", "Full_indep"),
                "p1_tgc_matrix": cal_p1_grid,
                "halted_mask_matrix": cal_halted_grid,
                "full_tgc_matrix": cal_full_grid,
            }
            _write_json(out_dir / "stage_d_calibration.json", stage_d_cal)
            print(
                f"[path_e] Stage D Calibration DONE in {stage_d_cal['elapsed_s']}s: "
                f"P1_step8={cal_p1_totals}, Full={cal_full_totals}, halted={sum(cal_halted_totals)}/{4*len(cal_tasks)}, "
                f"halting_mismatches={halted_outcome_mismatches}, decision={cal_diag.decision} -> {eval_policy_arm}",
                flush=True,
            )

        # =====================================================================
        # STAGE E: Disjoint 6-Family Live Evaluation (`ranked_fams[6:12]`, 18 Tasks = 72 Cells)
        # =====================================================================
        n_eval_cells = len(eval_tasks) * 4
        eval_tag = f"{len(eval_fams)}fam"
        disjoint_eval_200seed: Optional[Dict[str, Any]] = None
        if resume_eval_e0_e2_dir is not None:
            prev_eval_prov = json.loads((resume_eval_e0_e2_dir / "path_e_provenance.json").read_text(encoding="utf-8"))
            if prev_eval_prov.get("config_sha256") != config_sha:
                raise RuntimeError(
                    f"PATH E E0+E2 RESUME REFUSED: config_sha256={prev_eval_prov.get('config_sha256')!r} != {config_sha!r}"
                )
            for copy_fn in (
                "stage_e_arm_full_forked.json",
                "stage_e_full_forked_reveal_ledger.json",
                "stage_e_arm_cpps_hc.json",
                "stage_e_cpps_hc_cells.jsonl",
                "stage_e_cpps_hc_reveal_ledger.json",
            ):
                src_cp = resume_eval_e0_e2_dir / copy_fn
                if not src_cp.is_file():
                    raise RuntimeError(f"PATH E E0+E2 RESUME REFUSED: missing {src_cp}")
                (out_dir / copy_fn).write_bytes(src_cp.read_bytes())
            st_e0, disk_e0, err_e0 = inspect_stage_e_reveal_commit_record_disk(
                out_dir / "stage_e_full_forked_reveal_ledger.json"
            )
            if st_e0 != "valid" or disk_e0 is None:
                raise RuntimeError(f"Resumed Stage E0 ledger invalid ({st_e0}): {err_e0}")
            ref_outcomes: Dict[Tuple[int, int], int] = {}
            for w in disk_e0["waves"]:
                for item in w:
                    ref_outcomes[(int(item[0]), int(item[1]))] = int(item[2])
            if len(ref_outcomes) != n_eval_cells:
                raise RuntimeError(f"Resumed Stage E0 expected {n_eval_cells} cells, got {len(ref_outcomes)}.")
            arm_e0 = json.loads((out_dir / "stage_e_arm_full_forked.json").read_text(encoding="utf-8"))
            arm_e2 = json.loads((out_dir / "stage_e_arm_cpps_hc.json").read_text(encoding="utf-8"))
            e0_elapsed_s = float(arm_e0["elapsed_s"])
            cal_halted_frac = sum(cal_halted_totals) / max(1, 4 * len(cal_tasks))
            p1_to_full_ratio = min(1.0, cal_p1_wall_s / max(1e-6, cal_full_wall_s))
            est_eval_p1_s = e0_elapsed_s * p1_to_full_ratio
            est_unhalted_full_s = max(150.0, (1.0 - cal_halted_frac) * e0_elapsed_s)
            print(
                f"[path_e] Stage E0 ({e0_elapsed_s}s) + Stage E2 ({arm_e2['elapsed_s']}s) RESUMED & VERIFIED "
                f"(config_sha256={config_sha[:16]}...)",
                flush=True,
            )
        else:
            print(
                f"[path_e] === Stage E0: Live Full Reference Cohort on {len(eval_fams)} Disjoint Families ({len(eval_tasks)} Tasks) ===",
                flush=True,
            )
            t_e0 = time.monotonic()
            flush_e0 = client.verify_flush_with_sentinel(tok)
            rev_e0 = out_dir / "stage_e_full_forked_reveal_ledger.json"
            chk_e0 = out_dir / "stage_e_full_forked_cells.jsonl"
            backend_e0 = SGLangAppWorldBackend(
                pool=pool,
                tokenizer=tok,
                llm_client=client,
                regime=regime,
                full_harnesses=r_full_h,
                p1_harnesses=r_p1_h,
                step_timeout_s=step_timeout_s,
                task_timeout_s=min(task_timeout_s, max(30.0, _remaining_s() - 60.0)),
                checkpoint_path=chk_e0,
                reveal_ledger_path=rev_e0,
                failed_wave_work_path=out_dir / "stage_e_full_forked_failed_work.jsonl",
                config_sha256=config_sha,
                expected_digest_kind=expected_digest_kind,
                p1_halting_gated=True,
            )
            rec_e0 = run_sealed_cohort_policy(
                cohort_id=f"dev_path_e_eval_{eval_tag}_full_forked",
                tasks=eval_tasks,
                M=len(r_full_h),
                tie_ranks=PATH_D_TIE_RANKS,
                regime=regime,
                policy_arm="fixed_full_no_proxy",
                backend=backend_e0,
                model=None,
                harness_roster_sha256=compute_harness_roster_sha256(r_full_h),
                delta=0.05,
                b_cells=PATH_D_B_CELLS,
                selector_seed_stage0=PATH_D_SELECTOR_SEED,
                selector_seed_stage1=PATH_D_SELECTOR_SEED + 1,
                audit_seed_provider=lambda _route: PATH_D_AUDIT_SEED,
                evaluate_reference=True,
            )
            st_e0, disk_e0, err_e0 = inspect_stage_e_reveal_commit_record_disk(rev_e0)
            if st_e0 != "valid" or disk_e0 is None:
                raise RuntimeError(f"Stage E0 forked full commit ledger invalid ({st_e0}): {err_e0}")
            ref_outcomes: Dict[Tuple[int, int], int] = {}
            eval_full_grid = [[0] * 4 for _ in range(len(eval_tasks))]
            for w in disk_e0["waves"]:
                for item in w:
                    i_r, c_r, v_r = int(item[0]), int(item[1]), int(item[2])
                    ref_outcomes[(i_r, c_r)] = v_r
                    eval_full_grid[i_r][c_r] = v_r
            if len(ref_outcomes) != n_eval_cells:
                raise RuntimeError(
                    f"Stage E0 expected {n_eval_cells} full reference cells, got {len(ref_outcomes)}."
                )
            eval_full_totals = [sum(eval_full_grid[i][c] for i in range(len(eval_tasks))) for c in range(4)]
            r0_eval_anchor_checked = 0
            r0_eval_anchor_matched = 0
            for i_t, td in enumerate(eval_tasks):
                if td.task_id in c0_ref_full:
                    r0_eval_anchor_checked += 1
                    if eval_full_grid[i_t][0] == int(c0_ref_full[td.task_id]["tgc_pass"]):
                        r0_eval_anchor_matched += 1

            e0_elapsed_s = time.monotonic() - t_e0
            arm_e0 = {
                "status": "measured",
                "elapsed_s": round(e0_elapsed_s, 2),
                "flush_sentinel_proof": flush_e0,
                "policy_arm": "fixed_full_no_proxy",
                "winner_index": rec_e0.winner,
                "winner_name": r_full_h[rec_e0.winner].name,
                "full_tgc_totals": eval_full_totals,
                "paid_cells": rec_e0.paid_cells,
                "paid_tasks": rec_e0.paid_tasks,
                "paid_waves": rec_e0.paid_waves,
                "execution_wall_ms": round(rec_e0.execution_reported_ms, 2),
                "controller_wall_ms": round(rec_e0.controller_wall_ms, 2),
                "residency_diagnostics": backend_e0.residency_diagnostics(),
                "r0_vs_phase1b_c0_checked": r0_eval_anchor_checked,
                "r0_vs_phase1b_c0_matched": r0_eval_anchor_matched,
                "route_commit_sha256": rec_e0.route_commit_sha256,
                "full_tgc_matrix": eval_full_grid,
            }
            _write_json(out_dir / "stage_e_arm_full_forked.json", arm_e0)
            print(
                f"[path_e] Stage E0 Full Reference DONE in {arm_e0['elapsed_s']}s: totals={eval_full_totals}, "
                f"winner={arm_e0['winner_name']}, r0_anchor={r0_eval_anchor_matched}/{r0_eval_anchor_checked}",
                flush=True,
            )

            # --- Arm E2 (Primary Theorem 2(a) Live Arm, executed immediately after E0!): `atomic_cell_cpps_hc` ---
            cal_halted_frac = sum(cal_halted_totals) / max(1, 4 * len(cal_tasks))
            p1_to_full_ratio = min(1.0, cal_p1_wall_s / max(1e-6, cal_full_wall_s))
            est_eval_p1_s = e0_elapsed_s * p1_to_full_ratio
            est_unhalted_full_s = max(150.0, (1.0 - cal_halted_frac) * e0_elapsed_s)
            req_e2_s = max(600.0, 1.15 * est_eval_p1_s + est_unhalted_full_s + 75.0)
            rem_before_e2 = _remaining_s()
            disjoint_eval_200seed: Optional[Dict[str, Any]] = None
            if rem_before_e2 < req_e2_s and deadline_mono is not None:
                arm_e2: Dict[str, Any] = {
                    "status": "not_measured",
                    "reason": (
                        f"conservative_allocation_reserve_rem_{round(rem_before_e2, 1)}s"
                        f"_lt_req_{round(req_e2_s, 1)}s"
                    ),
                    "required_reserve_s": round(req_e2_s, 2),
                }
            else:
                print(
                    f"[path_e] === Stage E2: Live Theorem 2(a) Atomic-Cell CPPS-HC on Disjoint {len(eval_tasks)}-Task Cohort ===",
                    flush=True,
                )
                t_e2 = time.monotonic()
                flush_e2 = client.verify_flush_with_sentinel(tok)
                rev_e2 = out_dir / "stage_e_cpps_hc_reveal_ledger.json"
                chk_e2 = out_dir / "stage_e_cpps_hc_cells.jsonl"
                backend_e2 = SGLangAppWorldBackend(
                    pool=pool,
                    tokenizer=tok,
                    llm_client=client,
                    regime=regime,
                    full_harnesses=r_full_h,
                    p1_harnesses=r_p1_h,
                    step_timeout_s=step_timeout_s,
                    task_timeout_s=min(task_timeout_s, max(30.0, _remaining_s() - 60.0)),
                    checkpoint_path=chk_e2,
                    reveal_ledger_path=rev_e2,
                    failed_wave_work_path=out_dir / "stage_e_cpps_hc_failed_work.jsonl",
                    config_sha256=config_sha,
                    expected_digest_kind=expected_digest_kind,
                    reference_outcomes=dict(ref_outcomes),
                    p1_halting_gated=True,
                    enable_p1_continuation=enable_p1_continuation,
                )
                backend_e2.begin_cohort_run(f"dev_path_e_eval_{eval_tag}_cpps_hc", eval_tasks, expected_num_candidates=4)
                t_e2_ctrl0 = time.monotonic()
                p1_mat_e2, p1_ms_e2, _ = backend_e2.run_p1_proxy(eval_tasks)
                hm_e2 = backend_e2.last_p1_halted_mask()
                if hm_e2 is None:
                    raise RuntimeError("Stage E2 missing last_p1_halted_mask after run_p1_proxy.")
                audit_ms_acc = [0.0]

                def _live_hc_oracle(batch_coords: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
                    backend_e2.task_timeout_s = min(task_timeout_s, max(30.0, _remaining_s() - 60.0))
                    res_b, b_ms = backend_e2.execute_cell_batch(eval_tasks, batch_coords)
                    audit_ms_acc[0] += b_ms
                    return res_b

                res_hc = run_atomic_cell_cpps_halting(
                    p1_mat_e2,
                    hm_e2,
                    _live_hc_oracle,
                    PATH_D_TIE_RANKS,
                    delta=0.05,
                    b_cells=PATH_D_B_CELLS,
                    seed=PATH_D_AUDIT_SEED,
                )
                e2_ctrl_ms = (time.monotonic() - t_e2_ctrl0) * 1000.0
                st_e2, disk_e2, err_e2 = inspect_stage_e_reveal_commit_record_disk(rev_e2)
                if st_e2 != "valid" or disk_e2 is None:
                    raise RuntimeError(f"Stage E2 authoritative disk commit invalid ({st_e2}): {err_e2}")
                if int(disk_e2.get("committed_checkpoint_bytes", 0)) > 0:
                    verify_committed_stage_e_checkpoint_prefix(chk_e2, disk_e2)
                waves_e2 = [list(w) for w in disk_e2["waves"]]
                cells_e2 = [(int(it[0]), int(it[1])) for w in waves_e2 for it in w]
                if len(waves_e2) != int(res_hc.paid_waves) or len(cells_e2) != int(res_hc.paid_cells):
                    raise RuntimeError(
                        f"Stage E2 disk waves/cells ({len(waves_e2)}, {len(cells_e2)}) != receipt "
                        f"({res_hc.paid_waves}, {res_hc.paid_cells})."
                    )
                agree_e2 = compute_revealed_cell_reference_agreement_from_waves(waves_e2, ref_outcomes)
                if res_hc.paid_cells > 0 and agree_e2.get("all_matched") is not True:
                    raise RuntimeError(f"Stage E2 revealed-cell reference mismatch: {agree_e2}")
                e2_halted_checked = sum(hm_e2[i][c] for i in range(len(eval_tasks)) for c in range(4))
                e2_halted_mismatches = sum(
                    1
                    for i in range(len(eval_tasks))
                    for c in range(4)
                    if hm_e2[i][c] == 1 and int(p1_mat_e2[i][c]) != int(ref_outcomes[(i, c)])
                )
                if e2_halted_mismatches > 0:
                    raise RuntimeError(
                        f"Stage E2 halting invariance violated: {e2_halted_mismatches}/{e2_halted_checked} cells!"
                    )
                win_tgc_e2, win_match_e2 = backend_e2.aggregate_winner_tgc_and_exact_match(
                    eval_tasks, PATH_D_TIE_RANKS, res_hc.winner
                )
                arm_e2 = {
                    "status": "measured",
                    "elapsed_s": round(time.monotonic() - t_e2, 2),
                    "flush_sentinel_proof": flush_e2,
                    "policy_arm": "atomic_cell_cpps_hc",
                    "winner_index": res_hc.winner,
                    "winner_name": r_full_h[res_hc.winner].name,
                    "exact_winner_match_vs_separate_reference": win_match_e2,
                    "winner_reference_tgc": win_tgc_e2,
                    "p1_tgc_totals": [sum(p1_mat_e2[i][c] for i in range(len(eval_tasks))) for c in range(4)],
                    "halted_cell_totals_by_cand": [sum(hm_e2[i][c] for i in range(len(eval_tasks))) for c in range(4)],
                    "halted_cells_total": e2_halted_checked,
                    "halting_outcome_mismatches": e2_halted_mismatches,
                    "p1_cells_purchased": n_eval_cells,
                    "full_audit_cells_purchased": res_hc.paid_cells,
                    "paid_tasks": res_hc.paid_tasks,
                    "paid_waves": res_hc.paid_waves,
                    "early_certificate": res_hc.early_certificate,
                    "globally_determined": res_hc.globally_determined,
                    "p1_wall_ms": round(p1_ms_e2, 2),
                    "audit_wall_ms": round(audit_ms_acc[0], 2),
                    "controller_wall_ms": round(e2_ctrl_ms, 2),
                    "revealed_cell_reference_agreement": agree_e2,
                    "residency_diagnostics": backend_e2.residency_diagnostics(),
                    "p1_tgc_matrix": [list(r) for r in p1_mat_e2],
                    "halted_mask_matrix": [list(r) for r in hm_e2],
                }
                print(
                    f"[path_e] Stage E2 CPPS-HC DONE in {arm_e2['elapsed_s']}s: winner={arm_e2['winner_name']} "
                    f"(match={win_match_e2}), full_cells={res_hc.paid_cells}/{n_eval_cells}, halted={e2_halted_checked}/{n_eval_cells}",
                    flush=True,
                )

                # Paired 200-seed offline audit comparison on the fresh live-measured disjoint `eval` matrices (<0.5s CPU)
                from gateaudit.certifier import (
                    make_matrix_oracle,
                    run_atomic_cell_cpps,
                    run_full_row_polling,
                    run_row_cpps,
                    run_row_cpps_halting,
                )

                _eval_mem_oracle = make_matrix_oracle(eval_full_grid, len(eval_tasks), 4)
                true_eval_w = min(range(4), key=lambda c: (-eval_full_totals[c], PATH_D_TIE_RANKS[c]))
                rep_arms: Dict[str, List[Tuple[int, bool]]] = {
                    "atomic_cell_cpps_hc": [],
                    "row_cpps_hc": [],
                    "atomic_cell_cpps": [],
                    "row_cpps": [],
                    "row_poll": [],
                }
                for sd in range(1001, 1201):
                    r_ahc = run_atomic_cell_cpps_halting(
                        p1_mat_e2, hm_e2, _eval_mem_oracle, PATH_D_TIE_RANKS, delta=0.05, b_cells=PATH_D_B_CELLS, seed=sd
                    )
                    r_rhc = run_row_cpps_halting(
                        p1_mat_e2, hm_e2, _eval_mem_oracle, PATH_D_TIE_RANKS, delta=0.05, b_cells=PATH_D_B_CELLS, seed=sd
                    )
                    r_a2 = run_atomic_cell_cpps(
                        p1_mat_e2, _eval_mem_oracle, PATH_D_TIE_RANKS, delta=0.05, b_cells=PATH_D_B_CELLS, seed=sd
                    )
                    r_r2 = run_row_cpps(
                        p1_mat_e2, _eval_mem_oracle, PATH_D_TIE_RANKS, delta=0.05, b_cells=PATH_D_B_CELLS, seed=sd
                    )
                    r_rp = run_full_row_polling(
                        len(eval_tasks), 4, _eval_mem_oracle, PATH_D_TIE_RANKS, delta=0.05, b_cells=PATH_D_B_CELLS, seed=sd
                    )
                    rep_arms["atomic_cell_cpps_hc"].append((r_ahc.paid_cells, r_ahc.winner != true_eval_w))
                    rep_arms["row_cpps_hc"].append((r_rhc.paid_cells, r_rhc.winner != true_eval_w))
                    rep_arms["atomic_cell_cpps"].append((r_a2.paid_cells, r_a2.winner != true_eval_w))
                    rep_arms["row_cpps"].append((r_r2.paid_cells, r_r2.winner != true_eval_w))
                    rep_arms["row_poll"].append((r_rp.paid_cells, r_rp.winner != true_eval_w))
                disjoint_eval_200seed = {
                    "n_seeds": 200,
                    "n_eval_cells": n_eval_cells,
                    "true_winner_index": true_eval_w,
                    "arms": {
                        k: {
                            "mean_paid_cells": round(sum(x[0] for x in vs) / len(vs), 2),
                            "saving_frac_vs_full": round(1.0 - (sum(x[0] for x in vs) / len(vs)) / n_eval_cells, 4),
                            "wrong_winner_rate": round(sum(1 for x in vs if x[1]) / len(vs), 4),
                        }
                        for k, vs in rep_arms.items()
                    },
                }
            _write_json(out_dir / "stage_e_arm_cpps_hc.json", arm_e2)

        # --- Arm E1: Disjoint-Calibrated Prospective Selector (`run_stage_e_live_smoke`, gated on empirical reserve) ---
        obs_eval_p1_s = (
            float(arm_e2["p1_wall_ms"]) / 1000.0 if arm_e2.get("status") == "measured" else est_eval_p1_s
        )
        est_e1_audit_s = est_unhalted_full_s if enable_p1_continuation else e0_elapsed_s
        req_e1_s = max(900.0, 1.15 * (obs_eval_p1_s + est_e1_audit_s) + 120.0)
        rem_before_e1 = _remaining_s()
        if skip_stage_e1:
            from gateaudit.selector import select_stage0_pre_proxy

            s0_cpu_act = (
                select_stage0_pre_proxy(
                    N=len(eval_tasks),
                    M=len(r_full_h),
                    tie_ranks=PATH_D_TIE_RANKS,
                    model=sel_e,
                    initial_residency=0.0,
                    delta=0.05,
                    b_cells=PATH_D_B_CELLS,
                    selector_seed=PATH_D_SELECTOR_SEED,
                ).action
                if sel_e is not None
                else eval_policy_arm
            )
            arm_e1 = {
                "status": "skipped_duplicate_full_forked_stage0_verified",
                "policy_arm": eval_policy_arm,
                "calibration_source": cal_source,
                "stage0_action": s0_cpu_act,
                "reason": "skip_stage_e1_enabled_to_prioritize_e0_e2_e3",
            }
        elif rem_before_e1 < req_e1_s and deadline_mono is not None:
            arm_e1: Dict[str, Any] = {
                "status": "not_measured",
                "policy_arm": eval_policy_arm,
                "calibration_source": cal_source,
                "reason": (
                    f"conservative_allocation_reserve_rem_{round(rem_before_e1, 1)}s"
                    f"_lt_req_{round(req_e1_s, 1)}s"
                ),
                "required_reserve_s": round(req_e1_s, 2),
            }
        else:
            print(f"[path_e] === Stage E1: Live {eval_policy_arm} on Disjoint {len(eval_tasks)}-Task Cohort ===", flush=True)
            arm_e1 = run_stage_e_live_smoke(
                smoke_tasks=eval_tasks,
                ref_outcomes=ref_outcomes,
                cal_source=cal_source,
                smoke_policy_arm=eval_policy_arm,
                sel=sel_e,
                pool=pool,
                tok=tok,
                client=client,
                regime=regime,
                s_full_h=r_full_h,
                s_p1_h=r_p1_h,
                step_timeout_s=step_timeout_s,
                task_timeout_s=min(task_timeout_s, max(30.0, _remaining_s() - 60.0)),
                out_dir=out_dir,
                config_sha=config_sha,
                expected_digest_kind=expected_digest_kind,
                cohort_id=f"dev_path_e_eval_{eval_tag}_prospective",
                p1_halting_gated=True,
                enable_p1_continuation=enable_p1_continuation,
            )
            # Verify Theorem 2(a) halting invariance on all committed evaluation P1 cells!
            e1_rev_st, e1_rev_rec, _ = inspect_stage_e_reveal_commit_record_disk(
                out_dir / "stage_e_ordered_reveal_ledger.json"
            )
            e1_halted_checked = 0
            e1_halted_mismatches = 0
            if e1_rev_st == "valid" and e1_rev_rec is not None and int(e1_rev_rec.get("committed_checkpoint_bytes", 0)) > 0:
                e1_chk_rows = verify_committed_stage_e_checkpoint_prefix(
                    out_dir / "stage_e_live_audit_cells.jsonl", e1_rev_rec
                )
                tid_to_idx = {td.task_id: idx for idx, td in enumerate(eval_tasks)}
                for r_chk in e1_chk_rows:
                    if r_chk.get("phase") == "p1" and r_chk.get("halted_at_proxy_cap") is True:
                        e1_halted_checked += 1
                        ti = tid_to_idx[str(r_chk["task_id"])]
                        ci = int(r_chk["candidate"])
                        if int(r_chk["raw_tgc_pass"]) != int(ref_outcomes[(ti, ci)]):
                            e1_halted_mismatches += 1
            if e1_halted_mismatches > 0:
                raise RuntimeError(
                    f"Theorem 2(a) halting invariance violated on evaluation split E1: "
                    f"{e1_halted_mismatches}/{e1_halted_checked} halted cells disagreed with Full!"
                )
            arm_e1["eval_halting_invariance_checked_cells"] = e1_halted_checked
            arm_e1["eval_halting_outcome_mismatches"] = e1_halted_mismatches
            print(
                f"[path_e] Stage E1 DONE in {arm_e1['elapsed_s']}s: final_action={arm_e1['final_action']}, "
                f"winner={arm_e1['winner_name']}, full_cells={arm_e1['full_audit_cells_purchased']}/{n_eval_cells}, "
                f"halted_checked={e1_halted_checked} (mismatches={e1_halted_mismatches})",
                flush=True,
            )
        _write_json(out_dir / "stage_e_live_audit_smoke.json", arm_e1)

        # --- Arm E3: Optional Proxy-Free Row-Polling Comparator (`fixed_row_poll`, gated on empirical reserve) ---
        req_e3_s = max(780.0, 1.15 * e0_elapsed_s + 120.0)
        rem_before_e3 = _remaining_s()
        if rem_before_e3 < req_e3_s and deadline_mono is not None:
            arm_e3: Dict[str, Any] = {
                "status": "not_measured",
                "reason": (
                    f"conservative_allocation_reserve_rem_{round(rem_before_e3, 1)}s"
                    f"_lt_req_{round(req_e3_s, 1)}s"
                ),
                "required_reserve_s": round(req_e3_s, 2),
            }
        else:
            print(
                f"[path_e] === Stage E3: Live Proxy-Free Row Polling on Disjoint {len(eval_tasks)}-Task Cohort ===",
                flush=True,
            )
            t_e3 = time.monotonic()
            flush_e3 = client.verify_flush_with_sentinel(tok)
            rev_e3 = out_dir / "stage_e_row_poll_reveal_ledger.json"
            chk_e3 = out_dir / "stage_e_row_poll_cells.jsonl"
            backend_e3 = SGLangAppWorldBackend(
                pool=pool,
                tokenizer=tok,
                llm_client=client,
                regime=regime,
                full_harnesses=r_full_h,
                p1_harnesses=r_p1_h,
                step_timeout_s=step_timeout_s,
                task_timeout_s=min(task_timeout_s, max(30.0, _remaining_s() - 60.0)),
                checkpoint_path=chk_e3,
                reveal_ledger_path=rev_e3,
                failed_wave_work_path=out_dir / "stage_e_row_poll_failed_work.jsonl",
                config_sha256=config_sha,
                expected_digest_kind=expected_digest_kind,
                reference_outcomes=dict(ref_outcomes),
                p1_halting_gated=True,
            )
            rec_e3 = run_sealed_cohort_policy(
                cohort_id=f"dev_path_e_eval_{eval_tag}_row_poll",
                tasks=eval_tasks,
                M=len(r_full_h),
                tie_ranks=PATH_D_TIE_RANKS,
                regime=regime,
                policy_arm="fixed_row_poll",
                backend=backend_e3,
                model=None,
                harness_roster_sha256=compute_harness_roster_sha256(r_full_h),
                delta=0.05,
                b_cells=PATH_D_B_CELLS,
                selector_seed_stage0=PATH_D_SELECTOR_SEED,
                selector_seed_stage1=PATH_D_SELECTOR_SEED + 1,
                audit_seed_provider=lambda _route: PATH_D_AUDIT_SEED,
                evaluate_reference=True,
            )
            st_e3, disk_e3, err_e3 = inspect_stage_e_reveal_commit_record_disk(rev_e3)
            if st_e3 != "valid" or disk_e3 is None:
                raise RuntimeError(f"Stage E3 commit ledger invalid ({st_e3}): {err_e3}")
            if int(disk_e3.get("committed_checkpoint_bytes", 0)) > 0:
                verify_committed_stage_e_checkpoint_prefix(chk_e3, disk_e3)
            agree_e3 = compute_revealed_cell_reference_agreement_from_waves(disk_e3["waves"], ref_outcomes)
            if agree_e3.get("all_matched") is not True:
                raise RuntimeError(f"Stage E3 revealed-cell reference mismatch: {agree_e3}")
            arm_e3 = {
                "status": "measured",
                "elapsed_s": round(time.monotonic() - t_e3, 2),
                "flush_sentinel_proof": flush_e3,
                "policy_arm": "fixed_row_poll",
                "winner_index": rec_e3.winner,
                "winner_name": r_full_h[rec_e3.winner].name,
                "exact_winner_match_vs_separate_reference": rec_e3.oracle_correct_vs_cohort_winner,
                "winner_reference_tgc": rec_e3.winner_cohort_tgc,
                "paid_cells": rec_e3.paid_cells,
                "paid_tasks": rec_e3.paid_tasks,
                "paid_waves": rec_e3.paid_waves,
                "early_certificate": rec_e3.early_certificate,
                "audit_wall_ms": round(rec_e3.execution_reported_ms, 2),
                "controller_wall_ms": round(rec_e3.controller_wall_ms, 2),
                "revealed_cell_reference_agreement": agree_e3,
                "route_commit_sha256": rec_e3.route_commit_sha256,
            }
            print(
                f"[path_e] Stage E3 Row Poll DONE in {arm_e3['elapsed_s']}s: winner={arm_e3['winner_name']}, "
                f"paid_cells={rec_e3.paid_cells}/{n_eval_cells}",
                flush=True,
            )
        _write_json(out_dir / "stage_e_arm_row_poll.json", arm_e3)

    stage_e_payload = {
        "eval_families": list(eval_fams),
        "eval_task_count": len(eval_tasks),
        "arm_e0_full_forked": {k: v for k, v in arm_e0.items() if not k.endswith("_matrix")},
        "arm_e2_atomic_cell_cpps_hc": {k: v for k, v in arm_e2.items() if not k.endswith("_matrix")},
        "arm_e1_prospective": arm_e1,
        "arm_e3_row_poll": arm_e3,
        "disjoint_eval_200seed_audit_comparison": disjoint_eval_200seed,
    }
    summary = {
        "mode": "path_e_pilot",
        "elapsed_s": round(time.monotonic() - t_pilot, 2),
        "provenance": provenance,
        "stage_b": stage_b,
        "stage_d_calibration_6fam": {k: v for k, v in stage_d_cal.items() if not k.endswith("_matrix")},
        "stage_e_disjoint_6fam": stage_e_payload,
        "stage_e_disjoint_10fam": stage_e_payload,
        "telemetry": client.telemetry_snapshot().__dict__,
    }
    _write_json(out_dir / "path_e_summary.json", summary)
    print("\n=== PATH E PILOT SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="GateAudit Step-2 H100 Experiment Driver (dev only)")
    ap.add_argument(
        "--mode",
        choices=[
            "preflight",
            "phase1a_screen",
            "phase1b_dev",
            "path_d_pilot",
            "path_e_pilot",
            "path_e_resume",
            "path_e_colab_a100",
        ],
        required=True,
    )
    ap.add_argument("--model-dir", type=pathlib.Path, required=True)
    ap.add_argument("--appworld-root", type=pathlib.Path, required=True)
    ap.add_argument("--sglang-url", type=str, default="http://127.0.0.1:30000")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--step-timeout-s", type=float, default=180.0)
    ap.add_argument("--task-timeout-s", type=float, default=1200.0)
    ap.add_argument("--family-limit", type=int, default=3)
    ap.add_argument("--full-max-gen-tokens", type=int, default=4096)
    ap.add_argument("--regime", type=str, default="A_same_oracle_deterministic")
    ap.add_argument("--image-tag", type=str, default="lmsysorg/sglang:v0.5.10.post1-cu130-runtime")
    ap.add_argument("--deadline-epoch", type=float, default=None)
    ap.add_argument("--gate-receipt", type=pathlib.Path, default=None)
    ap.add_argument("--anchor-phase1b-dir", type=pathlib.Path, default=None)
    ap.add_argument("--resume-cal-dir", type=pathlib.Path, default=None)
    ap.add_argument("--resume-eval-e0-e2-dir", type=pathlib.Path, default=None)
    ap.add_argument("--skip-stage-e1", action="store_true")
    ap.add_argument("--amendment-id", type=str, default="")
    ap.add_argument("--pool-backend", choices=["appworld", "local_sqlite"], default="appworld")
    ap.add_argument("--use-mock-tokenizer", action="store_true")
    ap.add_argument("--dev-content-sha256", type=str, default="")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "preflight":
        _run_preflight(args.model_dir, args.appworld_root, args.sglang_url, args.out_dir)
    elif args.mode == "phase1a_screen":
        _run_phase1a_screen(
            args.model_dir,
            args.appworld_root,
            args.sglang_url,
            args.out_dir,
            args.num_workers,
            args.step_timeout_s,
            args.task_timeout_s,
            family_limit=args.family_limit,
            full_max_gen_tokens=args.full_max_gen_tokens,
            regime=args.regime,
            image_tag=args.image_tag,
        )
    elif args.mode == "phase1b_dev":
        _run_phase1b_dev(
            args.model_dir,
            args.appworld_root,
            args.sglang_url,
            args.out_dir,
            args.num_workers,
            args.step_timeout_s,
            args.task_timeout_s,
            full_max_gen_tokens=args.full_max_gen_tokens,
            gate_receipt_path=args.gate_receipt,
            amendment_id=args.amendment_id or None,
            regime=args.regime,
            image_tag=args.image_tag,
        )
    elif args.mode == "path_d_pilot":
        if not args.amendment_id.strip():
            raise SystemExit("PATH D REFUSED: --amendment-id is required.")
        _run_path_d_pilot(
            model_dir=args.model_dir,
            appworld_root=args.appworld_root,
            sglang_url=args.sglang_url,
            out_dir=args.out_dir,
            num_workers=args.num_workers,
            step_timeout_s=args.step_timeout_s,
            task_timeout_s=args.task_timeout_s,
            regime=args.regime,
            image_tag=args.image_tag,
            deadline_epoch=args.deadline_epoch,
            anchor_phase1b_dir=args.anchor_phase1b_dir,
            amendment_id=args.amendment_id.strip(),
            pool_backend=args.pool_backend,
            use_mock_tokenizer=args.use_mock_tokenizer,
            dev_extracted_content_sha256=(args.dev_content_sha256.strip() or None),
        )
    elif args.mode in ("path_e_pilot", "path_e_resume", "path_e_colab_a100"):
        if not args.amendment_id.strip():
            raise SystemExit("PATH E REFUSED: --amendment-id is required.")
        _run_path_e_pilot(
            model_dir=args.model_dir,
            appworld_root=args.appworld_root,
            sglang_url=args.sglang_url,
            out_dir=args.out_dir,
            num_workers=args.num_workers,
            step_timeout_s=args.step_timeout_s,
            task_timeout_s=args.task_timeout_s,
            regime=args.regime,
            image_tag=args.image_tag,
            deadline_epoch=args.deadline_epoch,
            anchor_phase1b_dir=args.anchor_phase1b_dir,
            amendment_id=args.amendment_id.strip(),
            pool_backend=args.pool_backend,
            use_mock_tokenizer=args.use_mock_tokenizer,
            dev_extracted_content_sha256=(args.dev_content_sha256.strip() or None),
            resume_cal_dir=args.resume_cal_dir,
            skip_stage_e1=bool(args.skip_stage_e1 or args.mode == "path_e_colab_a100"),
            allow_cross_hardware_cal_resume=bool(args.mode == "path_e_colab_a100"),
            resume_eval_e0_e2_dir=args.resume_eval_e0_e2_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
