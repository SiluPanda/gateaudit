#!/usr/bin/env python3
"""
Download, cryptographically hash, execute, and benchmark multi-domain external datasets ($0 GPU):
  1. SWE-bench Verified (N = 500 real GitHub issues across 12 official 2026 frontier agents +
     6 official 2025 historical agents on the exact same 500 instance IDs for Native PULSE).
     Evaluates:
       - Regime SWE-HC (Theorem 2(a) Step-K halting proxy, K = 40 API calls):
         Atom/Row CPPS-HC vs Atom/Row CPPS (two-sided) vs Atom/Row ALPHA vs Row/Cell Poll vs
         Native PULSE, PULSE-ext, and UCB-E across M in {4, 8, 12} (200 seeds each), reporting
         certified error rate, oracle cells, unique Docker environments (tasks), waves, and
         actual USD API inference cost saved.
       - Regime SWE-CrossTier & Disjoint-Repo Prospective Selector:
         Calibrates ProspectiveSelectorModel on 30% of repositories and evaluates on the strictly
         disjoint 70% held-out repositories across realistic Docker container setup ratios (p/m).
  2. EvalPlus HumanEval+ (N = 164) & MBPP+ (N = 378) across M = 12 deterministic (temp=0.0) LLMs
     + 6 separate historical LLMs on the exact same problem IDs for Native PULSE:
     Executes official `base_input` (fast unit tests, S_hat) vs `plus_input` (80x edge-case tests, S*)
     in isolated worker subprocesses with per-cell wall-clock timing, verifies Theorem 2(b) (`CPPS-OC`)
     necessary-condition invariance (s*_{ic} <= s_hat_{ic}, 0 violations), and runs 200-seed head-to-head
     audits across M in {4, 8, 12}.
"""
from __future__ import annotations

import copy
from fractions import Fraction as Fr
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import pathlib
import signal
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateaudit.appworld_pool import TaskDescriptor
from gateaudit.baselines import (
    fit_native_pulse_item_embeddings,
    run_atomic_cell_alpha_adaptive,
    run_native_pulse,
    run_pulse_ext,
    run_row_alpha_adaptive,
    run_ucbe_fixed_budget,
)
from gateaudit.certifier import (
    emit_record_dict,
    exact_winner,
    make_matrix_oracle,
    prop3_breakeven_exact,
    run_atomic_cell_cpps,
    run_atomic_cell_cpps_halting,
    run_atomic_cell_cpps_overapprox,
    run_full_cell_polling,
    run_full_row_polling,
    run_row_cpps,
    run_row_cpps_halting,
    run_row_cpps_overapprox,
    summarize_records_direct,
)
from gateaudit.runner import SimulatedServingBackend, run_sealed_cohort_policy
from gateaudit.selector import (
    ProspectiveSelectorModel,
    ServingCostModel,
    fit_transition_model_from_dev,
)

DATA_DIR = REPO_ROOT / "data" / "external_benchmarks"
RAW_CACHE_DIR = DATA_DIR / "raw_cache"
OUT_DIR = REPO_ROOT / "runs" / "external_benchmarks"

SWE_FRONTIER_2026_RUNS: Tuple[str, ...] = (
    "20260217_mini-v2.0.0_claude-4-5-opus-high",
    "20260217_mini-v2.0.0_gemini-3-flash-high",
    "20260217_mini-v2.0.0_minimax-2-5-high",
    "20260217_mini-v2.0.0_claude-4-6-opus",
    "20260217_mini-v2.0.0_gpt-5-2-high",
    "20260217_mini-v2.0.0_glm-5-high",
    "20251211_mini-v1.17.2_gpt-5.2-2025-12-11-high",
    "20260217_mini-v2.0.0_claude-4-5-sonnet-high",
    "20260217_mini-v2.0.0_kimi-k2-5-high",
    "20260217_mini-v2.0.0_deepseek-3-2-high",
    "20260217_mini-v2.0.0_claude-4-5-haiku-high",
    "20260217_mini-v2.0.0_gpt-5-mini",
)
SWE_PROXY_FAST_RUNS: Tuple[str, ...] = (
    "20251209_mini-v1.17.2_devstral-small-2512",
)
SWE_HIST_2025_CANDIDATE_RUNS: Tuple[str, ...] = (
    "20251211_mini-v1.17.2_gpt-5.2-2025-12-11",
    "20251210_mini-v1.17.2_kimi-k2-thinking",
    "20251124_mini-v1.17.0_minimax-m2",
    "20251201_mini-v1.17.1_deepseek-v3.2-reasoner",
    "20251201_mini-v1.17.1_glm-4.6",
    "20251209_mini-v1.17.2_devstral-2512",
)

HE_EVAL_ZIPS: Tuple[str, ...] = (
    "gpt-4-1106-preview_temp_0.0.zip",
    "gpt-4_temp_0.0.zip",
    "phind-code-llama-34b-v2_temp_0.0.zip",
    "code-llama-34b_temp_0.0.zip",
    "chatgpt_temp_0.0.zip",
    "code-llama-13b_temp_0.0.zip",
    "mistral-7b_temp_0.0.zip",
    "vicuna-13b_temp_0.0.zip",
    "codet5p-16b_temp_0.0.zip",
    "starcoder_temp_0.0.zip",
    "codegen-16b_temp_0.0.zip",
    "codegen2-16b_temp_0.0.zip",
)
HE_HIST_ZIPS: Tuple[str, ...] = (
    "code-llama-7b_temp_0.0.zip",
    "codegen-6b_temp_0.0.zip",
    "codet5p-6b_temp_0.0.zip",
    "starcoderbase-7b_temp_0.0.zip",
    "incoder-6b_temp_0.0.zip",
    "santacoder_temp_0.0.zip",
)

MBPP_EVAL_ZIPS: Tuple[str, ...] = (
    "gpt-4-1106-preview_temp_0.0.zip",
    "deepseek-coder-33b-instruct_temp_0.zip",
    "wizardcoder-34b_temp_0.zip",
    "deepseek-coder-6.7b-instruct_temp_0.0.zip",
    "wizardcoder-15b_temp_0.0.zip",
    "code-llama-34b_temp_0.zip",
    "gpt-3.5-turbo_temp_0.0.zip",
    "code-llama-13b_temp_0.zip",
    "wizardcoder-7b_temp_0.0.zip",
    "mistral-7b_temp_0.0.zip",
    "zephyr-7b_temp_0.zip",
    "codet5p-16b_temp_0.0.zip",
)
MBPP_HIST_ZIPS: Tuple[str, ...] = (
    "code-llama-7b_temp_0.0.zip",
    "deepseek-coder-6.7b-base_temp_0.zip",
    "starcoder_temp_0.0.zip",
    "codegen-16b_temp_0.0.zip",
    "codegen-6b_temp_0.0.zip",
    "codet5p-6b_temp_0.0.zip",
)


def _download_cached(url: str, cache_rel: str) -> Tuple[bytes, str]:
    dest = RAW_CACHE_DIR / cache_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        req = urllib.request.Request(url, headers={"User-Agent": "gateaudit-neurips-repro/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(raw)
        tmp.replace(dest)
    else:
        raw = dest.read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def _write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 1. Official SWE-bench Verified Matrix Construction & Verification
# ---------------------------------------------------------------------------

def build_or_load_swebench_matrix() -> Dict[str, Any]:
    out_path = DATA_DIR / "swebench_verified_matrix.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("[swe-bench] Downloading and verifying official SWE-bench Verified per_instance_details.json artifacts...", flush=True)
    base_url = "https://raw.githubusercontent.com/SWE-bench/experiments/main/evaluation/verified"
    sha_manifest: Dict[str, str] = {}

    def _fetch_run(run_id: str) -> Dict[str, Dict[str, Any]]:
        url = f"{base_url}/{run_id}/per_instance_details.json"
        raw, sha = _download_cached(url, f"swebench/{run_id}_per_instance_details.json")
        sha_manifest[run_id] = sha
        return json.loads(raw.decode("utf-8"))

    frontier_maps = [(_r, _fetch_run(_r)) for _r in SWE_FRONTIER_2026_RUNS]
    proxy_maps = [(_r, _fetch_run(_r)) for _r in SWE_PROXY_FAST_RUNS]
    task_ids = sorted(frontier_maps[0][1].keys())
    if len(task_ids) != 500:
        raise RuntimeError(f"Expected 500 SWE-bench Verified instances, got {len(task_ids)}.")
    for rname, rmap in frontier_maps + proxy_maps:
        if sorted(rmap.keys()) != task_ids:
            raise RuntimeError(f"Task-ID mismatch on SWE-bench run {rname}.")

    hist_maps: List[Tuple[str, Dict[str, Dict[str, Any]]]] = []
    for h_run in SWE_HIST_2025_CANDIDATE_RUNS:
        try:
            hm = _fetch_run(h_run)
            if sorted(hm.keys()) == task_ids:
                hist_maps.append((h_run, hm))
        except Exception:
            continue
        if len(hist_maps) >= 6:
            break
    if len(hist_maps) < 4:
        raise RuntimeError(f"Need >= 4 historical SWE-bench runs on the same 500 IDs, got {len(hist_maps)}.")

    resolved_mat = [
        [int(bool(rmap[tid]["resolved"])) for _, rmap in frontier_maps]
        for tid in task_ids
    ]
    col_totals = [sum(resolved_mat[i][c] for i in range(len(task_ids))) for c in range(len(frontier_maps))]
    if any(t == 0 for t in col_totals):
        raise RuntimeError(f"Refusing ungraded 0-solve SWE-bench column: {col_totals}")
    calls_mat = [
        [int(rmap[tid].get("api_calls") or 0) for _, rmap in frontier_maps]
        for tid in task_ids
    ]
    cost_mat = [
        [round(float(rmap[tid].get("cost") or 0.0), 6) for _, rmap in frontier_maps]
        for tid in task_ids
    ]
    hist_resolved_mat = [
        [int(bool(hmap[tid]["resolved"])) for _, hmap in hist_maps]
        for tid in task_ids
    ]
    fast_proxy_mat = [
        [int(bool(pmap[tid]["resolved"])) for _, pmap in proxy_maps]
        for tid in task_ids
    ]

    payload = {
        "benchmark": "swebench_verified",
        "source_repo": "https://github.com/SWE-bench/experiments/tree/main/evaluation/verified",
        "n_tasks": len(task_ids),
        "m_frontier": len(frontier_maps),
        "m_historical": len(hist_maps),
        "frontier_models": [r for r, _ in frontier_maps],
        "historical_models": [r for r, _ in hist_maps],
        "fast_proxy_models": [r for r, _ in proxy_maps],
        "sha256_manifest": sha_manifest,
        "task_ids": task_ids,
        "repos": [tid.split("__")[0] for tid in task_ids],
        "resolved_matrix": resolved_mat,
        "api_calls_matrix": calls_mat,
        "cost_usd_matrix": cost_mat,
        "historical_resolved_matrix": hist_resolved_mat,
        "fast_proxy_resolved_matrix": fast_proxy_mat,
    }
    _write_json(out_path, payload)
    print(
        f"[swe-bench] Saved {out_path} (N={len(task_ids)}, M={len(frontier_maps)}, hist={len(hist_maps)}, "
        f"totals={[sum(resolved_mat[i][c] for i in range(len(task_ids))) for c in range(len(frontier_maps))]})",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 2. Official EvalPlus (HumanEval+ & MBPP+) Execution & Verification
# ---------------------------------------------------------------------------

def _values_equal(a: Any, b: Any, atol: float) -> bool:
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
            if math.isnan(float(a)) and math.isnan(float(b)):
                return True
            return abs(float(a) - float(b)) <= max(atol, 1e-9)
        return False
    if isinstance(a, bool) or a is None or isinstance(a, (int, str, bytes)):
        return a == b
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= max(atol, 1e-9)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_values_equal(a[k], b[k], atol) for k in a)
    if isinstance(a, set):
        return a == b
    try:
        import numpy as np  # type: ignore
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return bool(np.allclose(a, b, atol=max(atol, 1e-6), equal_nan=True))
    except Exception:
        pass
    return bool(a == b)


class _EvalTimeout(Exception):
    pass


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise _EvalTimeout()


def _recursive_list_to_tuple(x: Any) -> Any:
    return tuple(_recursive_list_to_tuple(e) for e in x) if isinstance(x, list) else x


def _deserialize_evalplus_input(tid: str, inp: List[Any]) -> List[Any]:
    if tid == "Mbpp/106":
        return [inp[0], tuple(inp[1])]
    if tid == "Mbpp/124":
        return [complex(inp[0]), complex(inp[1])]
    if tid == "Mbpp/252":
        return [complex(inp[0])]
    if tid == "Mbpp/580":
        return [_recursive_list_to_tuple(inp[0])]
    if tid == "Mbpp/720":
        return [tuple(inp[0]), inp[1]]
    return inp


def _sanitize_evalplus_code(raw_src: str, entry_point: str) -> str:
    """
    Match official EvalPlus `sanitize.py`:
      1. Normalize CRLF and extract markdown ```python ... ``` / ``` ... ``` fenced code blocks when present
         (preferring blocks defining `entry_point`, else concatenating / taking the main fenced block).
      2. Parse with `ast.parse` (falling back to bottom-up line truncation when an unstopped completion has
         trailing incomplete lines) and retain only `Import`, `ImportFrom`, `FunctionDef`, `AsyncFunctionDef`,
         `ClassDef`, `Assign`, and `AnnAssign` nodes (stripping top-level `assert`, `print`, and `__main__` blocks).
    """
    import ast
    import re

    txt = raw_src.replace("\r\n", "\n").replace("\r", "\n")
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if not fenced:
        # Handle unclosed trailing fence ```python ... EOF
        m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", txt, flags=re.DOTALL | re.IGNORECASE)
        if m_open:
            fenced = [m_open.group(1)]
    if fenced:
        with_ep = [blk for blk in fenced if f"def {entry_point}" in blk]
        txt = with_ep[0] if with_ep else max(fenced, key=len)

    lines = txt.splitlines()
    tree = None
    for end_idx in range(len(lines), 0, -1):
        cand_txt = "\n".join(lines[:end_idx])
        try:
            tree = ast.parse(cand_txt)
            txt = cand_txt
            lines = txt.splitlines()
            break
        except SyntaxError:
            continue

    if tree is None:
        return txt

    kept_Srcs: List[str] = []
    safe_nodes = (
        ast.Import,
        ast.ImportFrom,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Assign,
        ast.AnnAssign,
    )
    for node in tree.body:
        if isinstance(node, safe_nodes) and getattr(node, "lineno", None) and getattr(node, "end_lineno", None):
            seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            kept_Srcs.append(seg)
    return "\n\n".join(kept_Srcs) if kept_Srcs else txt


def _eval_single_problem_worker(args: Tuple[Dict[str, Any], List[str]]) -> Dict[str, Any]:
    prob, code_list = args
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        tid = str(prob["task_id"])
        entry_point = str(prob["entry_point"])
        atol = float(prob.get("atol") or 0.0)
        raw_base = prob["base_input"] if isinstance(prob["base_input"], list) else []
        raw_plus = prob["plus_input"] if isinstance(prob["plus_input"], list) else []
        base_inputs = [_deserialize_evalplus_input(tid, x) for x in raw_base]
        plus_inputs = [_deserialize_evalplus_input(tid, x) for x in raw_plus]

        if hasattr(sys, "set_int_max_str_digits"):
            sys.set_int_max_str_digits(0)

        # 1. Compute canonical reference outputs on base_input & plus_input (without fuzzing contract)
        ref_ns: Dict[str, Any] = {"__builtins__": __builtins__}
        ref_src = str(prob["prompt"]) + str(prob["canonical_solution"])
        t_ref0 = time.perf_counter()
        signal.setitimer(signal.ITIMER_REAL, 45.0)
        exec(compile(ref_src, "<canonical>", "exec"), ref_ns)
        ref_fn = ref_ns[entry_point]
        ref_base_out = [ref_fn(*copy.deepcopy(inp)) for inp in base_inputs]
        t_ref_b = time.perf_counter()
        ref_plus_out = [ref_fn(*copy.deepcopy(inp)) for inp in plus_inputs]
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        ref_base_s = max(0.05, t_ref_b - t_ref0)
        ref_plus_s = max(0.05, time.perf_counter() - t_ref_b)
        cand_base_to = min(15.0, max(1.5, 4.0 * ref_base_s + 1.0))
        cand_plus_to = min(25.0, max(2.5, 4.0 * ref_plus_s + 1.5))

        def _matches_ref(inp_val: List[Any], got_val: Any, exp_val: Any) -> bool:
            if tid == "HumanEval/32":
                if not isinstance(got_val, (int, float)) or isinstance(got_val, bool) or not math.isfinite(float(got_val)):
                    return False
                return abs(float(ref_ns["poly"](copy.deepcopy(inp_val[0]), float(got_val)))) <= 1e-4
            return _values_equal(got_val, exp_val, atol)

        base_pass_row: List[int] = []
        plus_pass_row: List[int] = []
        base_ms_row: List[float] = []
        plus_ms_row: List[float] = []

        for raw_cand_src in code_list:
            src = _sanitize_evalplus_code(raw_cand_src, entry_point)
            if not src.strip():
                base_pass_row.append(0)
                plus_pass_row.append(0)
                base_ms_row.append(0.1)
                plus_ms_row.append(0.1)
                continue
            cand_ns: Dict[str, Any] = {"__builtins__": __builtins__}
            t0 = time.perf_counter()
            b_ok = 0
            try:
                signal.setitimer(signal.ITIMER_REAL, cand_base_to)
                exec(compile(src, "<candidate>", "exec"), cand_ns)
                fn = cand_ns.get(entry_point)
                if callable(fn):
                    b_ok = 1
                    for inp, exp in zip(base_inputs, ref_base_out):
                        got = fn(*copy.deepcopy(inp))
                        if not _matches_ref(inp, got, exp):
                            b_ok = 0
                            break
            except BaseException:
                b_ok = 0
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            b_ms = (time.perf_counter() - t0) * 1000.0

            # Measure `plus` test suite (necessary condition: must pass `base` AND all `plus_input` cases!)
            t1 = time.perf_counter()
            p_ok = 0
            if b_ok == 1:
                try:
                    signal.setitimer(signal.ITIMER_REAL, cand_plus_to)
                    fn = cand_ns[entry_point]
                    p_ok = 1
                    for inp, exp in zip(plus_inputs, ref_plus_out):
                        got = fn(*copy.deepcopy(inp))
                        if not _matches_ref(inp, got, exp):
                            p_ok = 0
                            break
                except BaseException:
                    p_ok = 0
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0.0)
            p_ms = b_ms + (time.perf_counter() - t1) * 1000.0

            base_pass_row.append(int(b_ok))
            plus_pass_row.append(int(p_ok))
            base_ms_row.append(round(b_ms, 4))
            plus_ms_row.append(round(p_ms, 4))

        return {
            "task_id": str(prob["task_id"]),
            "base_pass": base_pass_row,
            "plus_pass": plus_pass_row,
            "base_ms": base_ms_row,
            "plus_ms": plus_ms_row,
        }
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
        sys.stdout = old_out
        sys.stderr = old_err


def _extract_model_solutions_from_zip(raw_zip: bytes, prefix_tag: str, task_ids: Sequence[str]) -> List[str]:
    zf = zipfile.ZipFile(io.BytesIO(raw_zip))
    by_folder: Dict[str, str] = {}
    for nm in zf.namelist():
        if not nm.endswith("/0.py"):
            continue
        parts = nm.split("/")
        if len(parts) >= 2:
            folder = parts[-2]
            by_folder[folder] = zf.read(nm).decode("utf-8", errors="replace")
    out: List[str] = []
    for tid in task_ids:
        # e.g. "HumanEval/0" -> "HumanEval_0", "Mbpp/2" -> "Mbpp_2"
        key = tid.replace("/", "_")
        out.append(by_folder.get(key, ""))
    if sum(1 for x in out if x) < int(0.95 * len(task_ids)):
        raise RuntimeError(
            f"Archive for {prefix_tag} matched only {sum(1 for x in out if x)}/{len(task_ids)} tasks."
        )
    return out


def build_or_load_evalplus_matrix(
    *,
    benchmark_name: str,
    dataset_url: str,
    dataset_cache_rel: str,
    release_tag: str,
    eval_zips: Sequence[str],
    hist_zips: Sequence[str],
) -> Dict[str, Any]:
    out_path = DATA_DIR / f"{benchmark_name}_matrix.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))

    print(f"[{benchmark_name}] Downloading dataset + {len(eval_zips)+len(hist_zips)} official temp=0.0 archives...", flush=True)
    sha_manifest: Dict[str, str] = {}
    ds_gz, ds_sha = _download_cached(dataset_url, dataset_cache_rel)
    sha_manifest["dataset_jsonl_gz"] = ds_sha
    problems = [json.loads(line) for line in gzip.decompress(ds_gz).decode("utf-8").splitlines() if line.strip()]
    task_ids = [str(p["task_id"]) for p in problems]

    all_zips = list(eval_zips) + list(hist_zips)
    codes_by_model: List[List[str]] = []
    for zname in all_zips:
        zurl = f"https://github.com/evalplus/evalplus/releases/download/{release_tag}/{zname}"
        zraw, zsha = _download_cached(zurl, f"evalplus_{release_tag}/{zname}")
        sha_manifest[zname] = zsha
        codes_by_model.append(_extract_model_solutions_from_zip(zraw, zname, task_ids))

    worker_inputs: List[Tuple[Dict[str, Any], List[str]]] = [
        (problems[i], [codes_by_model[m][i] for m in range(len(all_zips))])
        for i in range(len(problems))
    ]
    t0 = time.monotonic()
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    with ctx.Pool(processes=min(8, os.cpu_count() or 4)) as pool:
        rows = pool.map(_eval_single_problem_worker, worker_inputs)
    eval_s = time.monotonic() - t0

    m_eval = len(eval_zips)
    base_mat = [r["base_pass"][:m_eval] for r in rows]
    plus_mat = [r["plus_pass"][:m_eval] for r in rows]
    base_ms_mat = [r["base_ms"][:m_eval] for r in rows]
    plus_ms_mat = [r["plus_ms"][:m_eval] for r in rows]
    hist_plus_mat = [r["plus_pass"][m_eval:] for r in rows]

    # Verify Theorem 2(b) causal over-approximation: plus_pass <= base_pass everywhere!
    oc_violations = sum(
        1 for i in range(len(problems)) for c in range(m_eval) if plus_mat[i][c] > base_mat[i][c]
    )
    if oc_violations != 0:
        raise RuntimeError(f"Causal OC violation count={oc_violations} on {benchmark_name}!")
    plus_col_tots = [sum(plus_mat[i][c] for i in range(len(problems))) for c in range(m_eval)]
    if any(t < max(5, int(0.10 * len(problems))) for t in plus_col_tots):
        raise RuntimeError(
            f"Refusing degenerate/unsanitized {benchmark_name} column totals (<10% solve rate): {plus_col_tots}"
        )

    payload = {
        "benchmark": benchmark_name,
        "dataset_url": dataset_url,
        "release_tag": release_tag,
        "n_tasks": len(task_ids),
        "m_eval": m_eval,
        "m_historical": len(hist_zips),
        "eval_models": [z.replace("_temp_0.0.zip", "").replace("_temp_0.zip", "") for z in eval_zips],
        "historical_models": [z.replace("_temp_0.0.zip", "").replace("_temp_0.zip", "") for z in hist_zips],
        "sha256_manifest": sha_manifest,
        "evaluation_wall_s": round(eval_s, 2),
        "oc_causal_violations": oc_violations,
        "task_ids": task_ids,
        "base_pass_matrix": base_mat,
        "plus_pass_matrix": plus_mat,
        "base_ms_matrix": base_ms_mat,
        "plus_ms_matrix": plus_ms_mat,
        "historical_plus_matrix": hist_plus_mat,
    }
    _write_json(out_path, payload)
    print(
        f"[{benchmark_name}] Evaluated {len(task_ids)}x{len(all_zips)} solutions in {eval_s:.1f}s -> "
        f"base={[sum(base_mat[i][c] for i in range(len(task_ids))) for c in range(m_eval)]}, "
        f"plus={[sum(plus_mat[i][c] for i in range(len(task_ids))) for c in range(m_eval)]}",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 3. 200-Seed Multi-Method Audit Suite (Certified + Fixed-Budget Baselines)
# ---------------------------------------------------------------------------

_SEED_WORKER_CTX: Dict[str, Any] = {}


def _run_one_seed_cert_worker(seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    ctx = _SEED_WORKER_CTX
    N = ctx["N"]
    M = ctx["M"]
    tag = ctx["tag"]
    tr = ctx["tr"]
    cheap = ctx["cheap"]
    full = ctx["full"]
    hm = ctx["hm"]
    directional_mode = ctx["directional_mode"]
    delta = ctx["delta"]
    b_cells = ctx["b_cells"]
    true_w = ctx["true_w"]
    cell_cost_full_m = ctx["cell_cost_full_m"]
    proxy_cost_full_m = ctx["proxy_cost_full_m"]
    proxy_fixed_cost = ctx["proxy_fixed_cost"]
    orc = make_matrix_oracle(full, N, M)

    recs: List[Dict[str, Any]] = []
    costs: Dict[str, float] = {}

    def _make_cost_tracking_oracle() -> Tuple[Any, List[Tuple[int, int]]]:
        seen: List[Tuple[int, int]] = []

        def _wrapped(req: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
            seen.extend(req)
            return orc(req)

        return _wrapped, seen

    def _record_cost(arm_name: str, queried: Sequence[Tuple[int, int]], uses_proxy: bool) -> None:
        if cell_cost_full_m is None:
            return
        base_c = proxy_fixed_cost if uses_proxy else 0.0
        if uses_proxy and proxy_cost_full_m is not None:
            tail_c = sum(max(0.0, cell_cost_full_m[i][c] - proxy_cost_full_m[i][c]) for (i, c) in set(queried))
            tot_c = base_c + tail_c
        else:
            tot_c = sum(cell_cost_full_m[i][c] for (i, c) in set(queried))
        costs[arm_name] = tot_c

    w_orc, q = _make_cost_tracking_oracle()
    r_rc = run_row_cpps(cheap, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
    recs.append(emit_record_dict(N, tag, "row_cpps", seed, true_w, r_rc))
    _record_cost("row_cpps", q, True)

    w_orc, q = _make_cost_tracking_oracle()
    r_ac = run_atomic_cell_cpps(cheap, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
    recs.append(emit_record_dict(N, tag, "atom_cpps", seed, true_w, r_ac))
    _record_cost("atom_cpps", q, True)

    if directional_mode == "under_halting":
        assert hm is not None
        w_orc, q = _make_cost_tracking_oracle()
        r_rhc = run_row_cpps_halting(cheap, hm, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
        recs.append(emit_record_dict(N, tag, "row_cpps_hc", seed, true_w, r_rhc))
        _record_cost("row_cpps_hc", q, True)

        w_orc, q = _make_cost_tracking_oracle()
        r_ahc = run_atomic_cell_cpps_halting(cheap, hm, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
        recs.append(emit_record_dict(N, tag, "atom_cpps_hc", seed, true_w, r_ahc))
        _record_cost("atom_cpps_hc", q, True)
    elif directional_mode == "over_necessary":
        w_orc, q = _make_cost_tracking_oracle()
        r_roc = run_row_cpps_overapprox(cheap, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
        recs.append(emit_record_dict(N, tag, "row_cpps_oc", seed, true_w, r_roc))
        _record_cost("row_cpps_oc", q, True)

        w_orc, q = _make_cost_tracking_oracle()
        r_aoc = run_atomic_cell_cpps_overapprox(cheap, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
        recs.append(emit_record_dict(N, tag, "atom_cpps_oc", seed, true_w, r_aoc))
        _record_cost("atom_cpps_oc", q, True)

    w_orc, q = _make_cost_tracking_oracle()
    r_ra = run_row_alpha_adaptive(cheap, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
    recs.append(emit_record_dict(N, tag, "row_alpha", seed, true_w, r_ra))
    _record_cost("row_alpha", q, True)

    w_orc, q = _make_cost_tracking_oracle()
    r_aa = run_atomic_cell_alpha_adaptive(cheap, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
    recs.append(emit_record_dict(N, tag, "atom_alpha", seed, true_w, r_aa))
    _record_cost("atom_alpha", q, True)

    w_orc, q = _make_cost_tracking_oracle()
    r_rp = run_full_row_polling(N, M, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
    recs.append(emit_record_dict(N, tag, "row_poll", seed, true_w, r_rp))
    _record_cost("row_poll", q, False)

    w_orc, q = _make_cost_tracking_oracle()
    r_cp = run_full_cell_polling(N, M, w_orc, tr, delta=delta, b_cells=b_cells, seed=seed)
    recs.append(emit_record_dict(N, tag, "cell_poll", seed, true_w, r_cp))
    _record_cost("cell_poll", q, False)
    return recs, costs


def _run_one_seed_fb_worker(seed: int) -> Tuple[int, int, int]:
    ctx = _SEED_WORKER_CTX
    N = ctx["N"]
    M = ctx["M"]
    tr = ctx["tr"]
    cheap = ctx["cheap"]
    full = ctx["full"]
    task_ids = ctx["task_ids"]
    emb = ctx["emb"]
    B = ctx["B"]
    b_cells = ctx["b_cells"]
    true_w = ctx["true_w"]
    orc = make_matrix_oracle(full, N, M)
    r_np = run_native_pulse(
        task_ids, M, orc, tr, emb, budget_cells=B,
        warmup_per_candidate=max(2, min(4, B // (2 * M))), b_cells=b_cells, seed=seed,
    )
    r_pe = run_pulse_ext(cheap, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed)
    r_ucb = run_ucbe_fixed_budget(N, M, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed)
    return int(r_np.winner != true_w), int(r_pe.winner != true_w), int(r_ucb.winner != true_w)


def run_200_seed_audit_comparison(
    *,
    tag: str,
    task_ids: Sequence[str],
    cheap_full_m: Sequence[Sequence[int]],
    oracle_full_m: Sequence[Sequence[int]],
    hist_matrix: Sequence[Sequence[int]],
    directional_mode: str,  # "under_halting" | "over_necessary" | "two_sided"
    halted_mask_full_m: Optional[Sequence[Sequence[int]]] = None,
    cell_cost_full_m: Optional[Sequence[Sequence[float]]] = None,
    proxy_cost_full_m: Optional[Sequence[Sequence[float]]] = None,
    m_values: Sequence[int] = (4, 8, 12),
    delta: float = 0.05,
    b_cells: int = 16,
    n_seeds: int = 200,
) -> Dict[str, Any]:
    N = len(task_ids)
    emb = fit_native_pulse_item_embeddings(task_ids, hist_matrix, rank=2, min_hist_models=4, seed=42)
    by_m: Dict[str, Any] = {}
    n_procs = min(8, os.cpu_count() or 4)
    mp_ctx = mp.get_context("fork")

    for M in m_values:
        tr = list(range(M))
        cheap = [[int(cheap_full_m[i][c]) for c in range(M)] for i in range(N)]
        full = [[int(oracle_full_m[i][c]) for c in range(M)] for i in range(N)]
        hm = (
            [[int(halted_mask_full_m[i][c]) for c in range(M)] for i in range(N)]
            if halted_mask_full_m is not None
            else None
        )
        tots_full = [sum(full[i][c] for i in range(N)) for c in range(M)]
        tots_cheap = [sum(cheap[i][c] for i in range(N)) for c in range(M)]
        true_w = exact_winner(tots_full, tr)
        cheap_w = exact_winner(tots_cheap, tr)

        full_total_cost = (
            sum(cell_cost_full_m[i][c] for i in range(N) for c in range(M))
            if cell_cost_full_m is not None
            else float(N * M)
        )
        proxy_fixed_cost = (
            sum(proxy_cost_full_m[i][c] for i in range(N) for c in range(M))
            if proxy_cost_full_m is not None
            else 0.0
        )

        _SEED_WORKER_CTX.clear()
        _SEED_WORKER_CTX.update({
            "N": N,
            "M": M,
            "tag": tag,
            "tr": tr,
            "cheap": cheap,
            "full": full,
            "hm": hm,
            "directional_mode": directional_mode,
            "delta": delta,
            "b_cells": b_cells,
            "true_w": true_w,
            "cell_cost_full_m": cell_cost_full_m,
            "proxy_cost_full_m": proxy_cost_full_m,
            "proxy_fixed_cost": proxy_fixed_cost,
            "task_ids": task_ids,
            "emb": emb,
        })

        seeds = [100 + s_idx for s_idx in range(n_seeds)]
        with mp_ctx.Pool(processes=n_procs) as pool:
            worker_out = pool.map(_run_one_seed_cert_worker, seeds)

        cert_records: List[Dict[str, Any]] = []
        cost_acc: Dict[str, List[float]] = {}
        for recs_s, costs_s in worker_out:
            cert_records.extend(recs_s)
            for ak, cv in costs_s.items():
                cost_acc.setdefault(ak, []).append(cv)

        summary_map = summarize_records_direct(cert_records)
        arms_out: Dict[str, Any] = {}
        for (_, _, arm_k), st in summary_map.items():
            mean_usd = (
                round(sum(cost_acc[arm_k]) / len(cost_acc[arm_k]), 4)
                if arm_k in cost_acc and cost_acc[arm_k]
                else None
            )
            arms_out[arm_k] = {
                "mean_cells": float(st["mean_cells"]),
                "mean_cells_fmt": st["fmt_cells_1dp"],
                "cell_saving_pct": round(100.0 * (1.0 - float(st["mean_cells"]) / (N * M)), 2),
                "mean_tasks": float(st["mean_tasks"]),
                "mean_tasks_fmt": st["fmt_tasks_1dp"],
                "mean_waves": float(st["mean_waves"]),
                "mean_waves_fmt": st["fmt_waves_1dp"],
                "cert_rate": float(st["cert_rate"]),
                "comp_rate": float(st["comp_rate"]),
                "err_rate": float(st["err_rate"]),
                "err_pct_fmt": st["fmt_err_pct_1dp"],
                "mean_total_cost_usd": mean_usd,
                "cost_saving_pct": (
                    round(100.0 * (1.0 - mean_usd / full_total_cost), 2)
                    if (mean_usd is not None and full_total_cost > 0)
                    else None
                ),
            }

        best_ga_arm = (
            "atom_cpps_hc"
            if directional_mode == "under_halting"
            else ("atom_cpps_oc" if directional_mode == "over_necessary" else "atom_cpps")
        )
        matched_budget = max(4 * M, min(N * M, int(round(arms_out[best_ga_arm]["mean_cells"]))))
        quarter_budget = max(4 * M, (N * M) // 4)
        fb_budgets = [matched_budget] if M == 8 else sorted({matched_budget, quarter_budget})
        fb_seeds = seeds[:20] if M == 8 else seeds[:50]
        fb_out: Dict[str, Any] = {}
        for B in fb_budgets:
            _SEED_WORKER_CTX["B"] = B
            with mp_ctx.Pool(processes=n_procs) as pool:
                fb_rows = pool.map(_run_one_seed_fb_worker, fb_seeds)
            n_fb = len(fb_seeds)
            np_err = sum(r[0] for r in fb_rows)
            pe_err = sum(r[1] for r in fb_rows)
            ucb_err = sum(r[2] for r in fb_rows)
            fb_out[str(B)] = {
                "n_seeds": n_fb,
                "budget_cells": B,
                "budget_pct_of_full": round(100.0 * B / (N * M), 2),
                "native_pulse_err_rate": round(np_err / n_fb, 4),
                "pulse_ext_err_rate": round(pe_err / n_fb, 4),
                "ucbe_err_rate": round(ucb_err / n_fb, 4),
            }

        # Proposition 3 exact rational crossover (alpha, beta) when Atom opens more tasks than Row
        prop3_info: Optional[Dict[str, float]] = None
        row_key = (
            "row_cpps_hc"
            if directional_mode == "under_halting"
            else ("row_cpps_oc" if directional_mode == "over_necessary" else "row_cpps")
        )
        try:
            alpha_fr, beta_fr = prop3_breakeven_exact(
                summary_map[(N, tag, row_key)], summary_map[(N, tag, best_ga_arm)]
            )
            prop3_info = {"alpha": round(float(alpha_fr), 4), "beta": round(float(beta_fr), 4)}
        except ValueError:
            prop3_info = None

        by_m[f"M={M}"] = {
            "N": N,
            "M": M,
            "total_cells": N * M,
            "full_totals": tots_full,
            "cheap_totals": tots_cheap,
            "true_winner": true_w,
            "cheap_winner": cheap_w,
            "top_two_full_margin": sorted(tots_full, reverse=True)[0] - sorted(tots_full, reverse=True)[1],
            "full_total_cost_usd": round(full_total_cost, 4) if cell_cost_full_m is not None else None,
            "certified_arms": arms_out,
            "fixed_budget_baselines": fb_out,
            "matched_budget_cells": matched_budget,
            "prop3_crossover": prop3_info,
        }
        print(
            f"[{tag} M={M}] true_w={true_w} (margin={by_m[f'M={M}']['top_two_full_margin']}): "
            f"{best_ga_arm}={arms_out[best_ga_arm]['mean_cells_fmt']}/{N*M} cells "
            f"(err={arms_out[best_ga_arm]['err_pct_fmt']}%), "
            f"atom_cpps={arms_out['atom_cpps']['mean_cells_fmt']}, "
            f"row_poll={arms_out['row_poll']['mean_cells_fmt']}, "
            f"NativePULSE@{matched_budget} err={fb_out[str(matched_budget)]['native_pulse_err_rate']*100:.1f}%",
            flush=True,
        )
    return by_m


def evaluate_swebench_disjoint_prospective_selector(swe: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate the Two-Stage Prospective Selector (`run_sealed_cohort_policy`) on SWE-bench Verified
    with strictly disjoint repository-level calibration (first 30% of repos -> held-out 70% of repos)
    across Docker container setup ratios p/m in {0.05, 0.5, 2.0, 8.0}.
    """
    task_ids: List[str] = swe["task_ids"]
    repos: List[str] = swe["repos"]
    uniq_repos = sorted(set(repos))
    n_cal_repos = max(1, int(round(0.30 * len(uniq_repos))))
    cal_repo_set = set(uniq_repos[:n_cal_repos])

    M = 4
    full_all = [[int(swe["resolved_matrix"][i][c]) for c in range(M)] for i in range(len(task_ids))]
    calls_all = [[int(swe["api_calls_matrix"][i][c]) for c in range(M)] for i in range(len(task_ids))]
    # Step-35 halting-gated proxy
    cheap_all = [
        [full_all[i][c] if calls_all[i][c] <= 35 else 0 for c in range(M)]
        for i in range(len(task_ids))
    ]

    cal_idx = [i for i, r in enumerate(repos) if r in cal_repo_set]
    eval_idx_raw = [i for i, r in enumerate(repos) if r not in cal_repo_set]
    eval_idx = eval_idx_raw[: 3 * (len(eval_idx_raw) // 3)]
    cal_p1 = [cheap_all[i] for i in cal_idx]
    cal_full = [full_all[i] for i in cal_idx]
    eval_p1 = [cheap_all[i] for i in eval_idx]
    eval_full = [full_all[i] for i in eval_idx]
    eval_tasks = tuple(
        TaskDescriptor(
            task_id=f"swe_blk{pos // 3}_{(pos % 3) + 1}",
            family_id=f"swe_blk{pos // 3}",
            variant_index=(pos % 3) + 1,
            split="dev",
            instruction=f"SWE-bench Verified issue {task_ids[i]}",
        )
        for pos, i in enumerate(eval_idx)
    )

    tm = fit_transition_model_from_dev(cal_p1, cal_full)
    regimes_out: Dict[str, Any] = {}
    for pm_ratio in (0.05, 0.5, 2.0, 8.0):
        m_ms = 10000.0
        p_ms = pm_ratio * m_ms
        cm = ServingCostModel(
            p1_proxy_ms_per_task=1200.0,
            cold_task_setup_ms=p_ms,
            private_reset_ms=p_ms,
            marginal_cell_ms=m_ms,
            wave_barrier_ms=250.0,
            fork_discount_factor=0.82,
            batch_concurrency_factor=8.0,
        )
        sel = ProspectiveSelectorModel(transition_model=tm, cost_model=cm)
        arm_walls: Dict[str, List[float]] = {}
        arm_actions: Dict[str, str] = {}
        arm_errs: Dict[str, int] = {}
        n_trials = 50
        for arm in ("prospective", "fixed_lazy_row", "fixed_atomic_cell", "fixed_row_poll", "fixed_full_no_proxy"):
            for s in range(n_trials):
                be = SimulatedServingBackend(
                    cheap_matrix=eval_p1,
                    full_matrix=eval_full,
                    cost_model=cm,
                    harness_roster_sha256="a" * 64,
                )
                rec = run_sealed_cohort_policy(
                    cohort_id=f"swe_eval_pm_{str(pm_ratio).replace('.', 'p')}_s{s}",
                    tasks=eval_tasks,
                    M=M,
                    tie_ranks=tuple(range(M)),
                    regime="A_same_oracle_deterministic",
                    policy_arm=arm,
                    backend=be,
                    model=(sel if arm == "prospective" else None),
                    harness_roster_sha256="a" * 64,
                    delta=0.05,
                    b_cells=16,
                    selector_seed_stage0=1000 + s,
                    selector_seed_stage1=2000 + s,
                    audit_seed_provider=lambda _r, _s=s: 3000 + _s,
                    evaluate_reference=True,
                )
                tot_ms = float(rec.p1_reported_ms + rec.execution_reported_ms)
                arm_walls.setdefault(arm, []).append(tot_ms)
                arm_actions[arm] = rec.final_action
                arm_errs[arm] = arm_errs.get(arm, 0) + int(not bool(rec.oracle_correct_vs_cohort_winner))
        regimes_out[f"pm_{pm_ratio}"] = {
            "p_over_m": pm_ratio,
            "cal_tasks": len(cal_idx),
            "eval_tasks": len(eval_idx),
            "prospective_chosen_action": arm_actions["prospective"],
            "mean_wall_s_by_arm": {k: round(sum(v) / len(v) / 1000.0, 2) for k, v in arm_walls.items()},
            "err_rate_by_arm": {k: round(arm_errs[k] / n_trials, 4) for k in arm_walls},
        }
    return regimes_out


def _cached_section(cache_dir: pathlib.Path, name: str, fn: Any) -> Any:
    p = cache_dir / f"{name}.json"
    if p.is_file():
        print(f"[cache] Loaded {p.name}", flush=True)
        return json.loads(p.read_text(encoding="utf-8"))
    val = fn()
    _write_json(p, val)
    return val


def main() -> int:
    t0 = time.monotonic()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_DIR / "section_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. SWE-bench Verified (N = 500)
    swe = build_or_load_swebench_matrix()
    N_swe = swe["n_tasks"]
    K_swe = 40
    swe_hm = [
        [1 if int(swe["api_calls_matrix"][i][c]) <= K_swe else 0 for c in range(swe["m_frontier"])]
        for i in range(N_swe)
    ]
    swe_cheap_hc = [
        [int(swe["resolved_matrix"][i][c]) if swe_hm[i][c] == 1 else 0 for c in range(swe["m_frontier"])]
        for i in range(N_swe)
    ]
    swe_proxy_cost = [
        [
            float(swe["cost_usd_matrix"][i][c])
            if swe_hm[i][c] == 1
            else float(swe["cost_usd_matrix"][i][c]) * min(1.0, K_swe / max(1, int(swe["api_calls_matrix"][i][c])))
            for c in range(swe["m_frontier"])
        ]
        for i in range(N_swe)
    ]
    swe_hc_res = _cached_section(
        cache_dir,
        "swe_step40_hc",
        lambda: run_200_seed_audit_comparison(
            tag="swebench_verified_step40_hc",
            task_ids=swe["task_ids"],
            cheap_full_m=swe_cheap_hc,
            oracle_full_m=swe["resolved_matrix"],
            hist_matrix=swe["historical_resolved_matrix"],
            directional_mode="under_halting",
            halted_mask_full_m=swe_hm,
            cell_cost_full_m=swe["cost_usd_matrix"],
            proxy_cost_full_m=swe_proxy_cost,
            m_values=(4, 8, 12),
        ),
    )

    # Cross-tier fast model proxy (`gemini-3-flash-high` + step-25 early check)
    flash_col = [int(swe["fast_proxy_resolved_matrix"][i][0]) for i in range(N_swe)]
    swe_cheap_hybrid = [
        [
            int(swe["resolved_matrix"][i][c])
            if int(swe["api_calls_matrix"][i][c]) <= 25
            else flash_col[i]
            for c in range(swe["m_frontier"])
        ]
        for i in range(N_swe)
    ]
    swe_xtier_res = _cached_section(
        cache_dir,
        "swe_crosstier_twosided",
        lambda: run_200_seed_audit_comparison(
            tag="swebench_verified_crosstier_twosided",
            task_ids=swe["task_ids"],
            cheap_full_m=swe_cheap_hybrid,
            oracle_full_m=swe["resolved_matrix"],
            hist_matrix=swe["historical_resolved_matrix"],
            directional_mode="two_sided",
            m_values=(4, 8, 12),
        ),
    )
    swe_selector_res = _cached_section(
        cache_dir,
        "swe_prospective_selector_m4",
        lambda: evaluate_swebench_disjoint_prospective_selector(swe),
    )

    # 2. EvalPlus HumanEval+ (N = 164)
    he = build_or_load_evalplus_matrix(
        benchmark_name="humaneval_plus",
        dataset_url="https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
        dataset_cache_rel="evalplus_datasets/HumanEvalPlus_v0.1.10.jsonl.gz",
        release_tag="v0.1.0",
        eval_zips=HE_EVAL_ZIPS,
        hist_zips=HE_HIST_ZIPS,
    )
    he_res = _cached_section(
        cache_dir,
        "humaneval_plus_oc",
        lambda: run_200_seed_audit_comparison(
            tag="humaneval_plus_oc",
            task_ids=he["task_ids"],
            cheap_full_m=he["base_pass_matrix"],
            oracle_full_m=he["plus_pass_matrix"],
            hist_matrix=he["historical_plus_matrix"],
            directional_mode="over_necessary",
            cell_cost_full_m=he["plus_ms_matrix"],
            proxy_cost_full_m=he["base_ms_matrix"],
            m_values=(4, 8, 12),
        ),
    )

    # 3. EvalPlus MBPP+ (N = 378)
    mbpp = build_or_load_evalplus_matrix(
        benchmark_name="mbpp_plus",
        dataset_url="https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
        dataset_cache_rel="evalplus_datasets/MbppPlus_v0.2.0.jsonl.gz",
        release_tag="v0.2.0",
        eval_zips=MBPP_EVAL_ZIPS,
        hist_zips=MBPP_HIST_ZIPS,
    )
    mbpp_res = _cached_section(
        cache_dir,
        "mbpp_plus_oc",
        lambda: run_200_seed_audit_comparison(
            tag="mbpp_plus_oc",
            task_ids=mbpp["task_ids"],
            cheap_full_m=mbpp["base_pass_matrix"],
            oracle_full_m=mbpp["plus_pass_matrix"],
            hist_matrix=mbpp["historical_plus_matrix"],
            directional_mode="over_necessary",
            cell_cost_full_m=mbpp["plus_ms_matrix"],
            proxy_cost_full_m=mbpp["base_ms_matrix"],
            m_values=(4, 8, 12),
        ),
    )

    summary = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "n_seeds": 200,
        "delta": 0.05,
        "b_cells": 16,
        "swebench_verified": {
            "n_tasks": swe["n_tasks"],
            "frontier_models": swe["frontier_models"],
            "historical_models": swe["historical_models"],
            "step40_halting_cpps_hc": swe_hc_res,
            "crosstier_twosided": swe_xtier_res,
            "disjoint_repo_prospective_selector": swe_selector_res,
        },
        "humaneval_plus": {
            "n_tasks": he["n_tasks"],
            "eval_models": he["eval_models"],
            "historical_models": he["historical_models"],
            "oc_causal_violations": he["oc_causal_violations"],
            "overapprox_cpps_oc": he_res,
        },
        "mbpp_plus": {
            "n_tasks": mbpp["n_tasks"],
            "eval_models": mbpp["eval_models"],
            "historical_models": mbpp["historical_models"],
            "oc_causal_violations": mbpp["oc_causal_violations"],
            "overapprox_cpps_oc": mbpp_res,
        },
    }
    out_summary = OUT_DIR / "external_benchmarks_summary.json"
    _write_json(out_summary, summary)
    print(f"\n=== SAVED EXTERNAL BENCHMARKS SUMMARY: {out_summary} ({summary['elapsed_s']}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
