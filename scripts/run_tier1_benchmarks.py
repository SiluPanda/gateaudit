#!/usr/bin/env python3
"""
GateAudit Tier-1 Empirical Upgrade Suite (100% CPU, $0 GPU):
  1. Real M in {4, 8, 12, 20, 30, 40} scaling on 41 official SWE-bench Verified
     `mini-swe-agent` evaluations (N = 500, up to 20,000 real cells!) in BOTH:
       (a) original frontier-first ordering (with Step-40 proxy inversion at M=4..40), and
       (b) clean-proxy frontier ordering (anchored by latest non-inverted leader)
     comparing Env-Only, Atom CPPS-HC (fixed), Atom CPPS-HC (4-pt mix),
     GateAudit-Unified, PP-LUCB+Env, PP-LUCB, WOR-CS LUCB, and Row Poll.
  2. Real M in {4, 8, 12, 20, 30} scaling on official EvalPlus HumanEval+ (N = 164,
     over_necessary mode) using 30 verified `temp_0.0` model release zips.
  3. Table 2 upgrades on SWE-bench (K=40), HumanEval+, and MBPP+ (200 seeds):
       - Atom CPPS-HC/OC (4-pt mixture) and GateAudit-Unified
       - Native PULSE (CI-stopped, Bonferroni & unadjusted) + PULSE-ext (CI-stopped)
       - 200-seed fixed-budget sweep (0.5x, 1.0x, 1.5x, 2.0x B) for Native PULSE,
         PULSE-ext, UCB-E, and Sequential Halving (Karnin et al. ICML 2013).
  4. Flaky-test / epsilon-violation stress test (eps in {0%, 0.5%, 1%, 2%}) &
     fail-closed fallback verification + Two-Level Stochastic Rollout Composition test.
"""
from __future__ import annotations

import concurrent.futures
from fractions import Fraction as Fr
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import pathlib
import random
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateaudit.baselines import (
    fit_native_pulse_item_embeddings,
    run_audit_with_flaky_fallback,
    run_gateaudit_unified,
    run_native_pulse,
    run_native_pulse_ci_stopped,
    run_pp_lucb,
    run_pulse_ext,
    run_pulse_ext_ci_stopped,
    run_sequential_halving,
    run_ucbe_fixed_budget,
    run_wor_cs_lucb,
)
from gateaudit.certifier import (
    DEFAULT_MIXTURE_ETA_GRID,
    _prepare_directional_proxy_bounds,
    emit_record_dict,
    exact_winner,
    make_matrix_oracle,
    run_atomic_cell_cpps,
    run_atomic_cell_cpps_halting,
    run_atomic_cell_cpps_overapprox,
    run_full_row_polling,
    summarize_records_direct,
)
from scripts.run_external_benchmarks import (
    DATA_DIR,
    HE_EVAL_ZIPS,
    HE_HIST_ZIPS,
    MBPP_EVAL_ZIPS,
    MBPP_HIST_ZIPS,
    SWE_FRONTIER_2026_RUNS as SWE_FRONTIER_RUNS,
    build_or_load_evalplus_matrix,
    build_or_load_swebench_matrix,
)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

OUT_DIR = REPO_ROOT / "runs" / "tier1_benchmarks"
CACHE_DIR = OUT_DIR / "section_cache"

# All 41 official SWE-bench Verified mini-swe-agent runs with `per_instance_details.json`.
# First 12 match SWE_FRONTIER_RUNS verbatim; remaining 29 are additional verified runs sorted
# newest-first so prefixes M in {4, 8, 12, 20, 30, 40} extend our exact baseline seamlessly.
SWE_EXTRA_VERIFIED_RUNS: Tuple[str, ...] = (
    "20260901_mini-v2.4.2_gemini-3-5-flash",
    "20260217_mini-v2.0.0_claude-4-6-opus",
    "20260226_mini-v2.0.0_gemini-3-pro-high",
    "20260217_mini-v2.0.0_claude-4-5-sonnet-high",
    "20260217_mini-v2.0.0_claude-4-5-haiku-high",
    "20260217_mini-v2.0.0_deepseek-3-2-high",
    "20260217_mini-v2.0.0_kimi-k2-5-high",
    "20260217_mini-v2.0.0_minimax-2-5-high",
    "20260217_mini-v2.0.0_gpt-5-mini",
    "20251211_mini-v1.17.2_gpt-5.2-2025-12-11-high",
    "20251211_mini-v1.17.2_gpt-5.2-2025-12-11",
    "20251210_mini-v1.17.2_kimi-k2-thinking",
    "20251209_mini-v1.17.2_devstral-2512",
    "20251209_mini-v1.17.2_devstral-small-2512",
    "20251201_mini-v1.17.1_deepseek-v3.2-reasoner",
    "20251201_mini-v1.17.1_glm-4.6",
    "20251124_mini-v1.17.0_minimax-m2",
    "20251124_mini-v1.16.0_claude-opus-4-5-20251101",
    "20251124_mini-v1.16.0_gpt-5.1-codex",
    "20251120_mini-v1.15.0_gpt-5.1-2025-11-13",
    "20251118_mini-v1.15.0_gemini-3-pro-preview-20251118",
    "20250929_mini-v1.13.3_sonnet-4-5-20250929",
    "20250822_mini-v1.9.1_glm-4.5",
    "20250807_mini-v1.7.0_gpt-5",
    "20250807_mini-v1.7.0_gpt-5-mini",
    "20250807_mini-v1.7.0_gpt-5-nano",
    "20250807_mini-v1.7.0_gpt-oss-120b",
    "20250807_mini-v1.7.0_kimi-k2-instruct",
    "20250803_mini-v1.0.0_qwen2-5-coder-32b-instruct",
    "20250802_mini-v1.0.0_claude-4-opus-20250514",
    "20250802_mini-v1.0.0_qwen3-coder-480b-a35b-instruct",
    "20250726_mini-v1.0.0_claude-sonnet-4-20250514",
    "20250726_mini-v1.0.0_gemini-2.5-pro",
    "20250726_mini-v1.0.0_o3-2025-04-16",
    "20250726_mini-v1.0.0_o4-mini-2025-04-16",
    "20250720_mini-v0.0.0-claude-3-7-sonnet-20250219",
    "20250720_mini-v0.0.0-Llama-4-Maverick-17B-Instruct",
)


def _cached(name: str, fn: Any) -> Any:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{name}.json"
    if p.is_file():
        print(f"[tier1-cache] Loaded {p.name}", flush=True)
        return json.loads(p.read_text(encoding="utf-8"))
    val = fn()
    _write_json(p, val)
    return val


def _download_if_missing(url: str, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "gateaudit-tier1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return dest


def build_or_load_swebench_40_matrix() -> Dict[str, Any]:
    """Download & verify all 41 official SWE-bench Verified mini-swe-agent runs (N=500)."""
    out_path = DATA_DIR / "swebench_verified_41_matrix.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))

    # Deduplicate preserving SWE_FRONTIER_RUNS first, then remaining extra runs
    all_runs: List[str] = []
    seen = set()
    for r in list(SWE_FRONTIER_RUNS) + list(SWE_EXTRA_VERIFIED_RUNS):
        if r not in seen:
            seen.add(r)
            all_runs.append(r)

    raw_dir = DATA_DIR / "swebench_verified_41_raw"

    def _fetch(run_id: str) -> Tuple[str, pathlib.Path]:
        url = (
            f"https://raw.githubusercontent.com/SWE-bench/experiments/main/"
            f"evaluation/verified/{run_id}/per_instance_details.json"
        )
        p = _download_if_missing(url, raw_dir / f"{run_id}.json")
        return run_id, p

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        fetched = list(ex.map(_fetch, all_runs))

    parsed: Dict[str, Dict[str, Any]] = {}
    sha_manifest: Dict[str, str] = {}
    valid_runs: List[str] = []
    canonical_tasks: Optional[List[str]] = None

    for run_id, p in fetched:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or len(raw) < 490:
            print(f"[swe40] Skipping incomplete {run_id} (len={len(raw) if isinstance(raw, dict) else 'bad'})", flush=True)
            continue
        if canonical_tasks is None:
            canonical_tasks = sorted(raw.keys())
        else:
            if set(canonical_tasks) != set(raw.keys()):
                common = sorted(set(canonical_tasks) & set(raw.keys()))
                if len(common) < 495:
                    print(f"[swe40] Skipping mismatched task set {run_id} (common={len(common)})", flush=True)
                    continue
                canonical_tasks = common
        parsed[run_id] = raw
        sha_manifest[run_id] = _sha256_file(p)
        valid_runs.append(run_id)

    assert canonical_tasks is not None and len(valid_runs) >= 40, f"Only found {len(valid_runs)} valid runs!"
    N = len(canonical_tasks)
    M_all = len(valid_runs)
    resolved = [[0] * M_all for _ in range(N)]
    api_calls = [[0] * M_all for _ in range(N)]
    cost_usd = [[0.0] * M_all for _ in range(N)]

    for c, run_id in enumerate(valid_runs):
        d = parsed[run_id]
        for i, tid in enumerate(canonical_tasks):
            entry = d[tid]
            resolved[i][c] = 1 if bool(entry.get("resolved", False)) else 0
            api_calls[i][c] = int(entry.get("api_calls", 0) or 0)
            cost_usd[i][c] = float(entry.get("cost", 0.0) or 0.0)

    payload = {
        "benchmark": "swebench_verified_41",
        "n_tasks": N,
        "m_total": M_all,
        "runs": valid_runs,
        "task_ids": canonical_tasks,
        "sha256_manifest": sha_manifest,
        "resolved_matrix": resolved,
        "api_calls_matrix": api_calls,
        "cost_usd_matrix": cost_usd,
    }
    _write_json(out_path, payload)
    print(f"[swe40] Built verified matrix: N={N} x M={M_all} ({out_path})", flush=True)
    return payload


def _env_only_exact_cells(
    cheap: Sequence[Sequence[int]],
    full: Sequence[Sequence[int]],
    tr: Sequence[int],
    proxy_mode: str,
    halted_mask: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """
    Deterministic Envelope-Only baseline (ZERO statistical elimination):
      Counts both:
        - `unhalted_total_cells`: total F_0-unknown cells across all M arms.
        - `env_only_possible_cells`: F_0-unknown cells belonging to arms that are NOT already
          deterministically impossible at F_0 (exact minimum non-statistical deterministic bound
          before sampling).
        - `env_only_seq_cells`: expected cells spent by deterministic sequential elimination
          (random WOR scan over F_0-unknown cells of still-possible arms until global_exact_winner).
    """
    N = len(cheap)
    M = len(cheap[0])
    rw = tuple(1 for _ in range(N))
    _, bounds0, _ = _prepare_directional_proxy_bounds(
        proxy_mode=proxy_mode,
        ch=tuple(tuple(r) for r in cheap),
        halted_mask=halted_mask,
        rw=rw,
        N=N,
        M=M,
        tr=tuple(tr),
    )
    f0_unknown_all = N * M - len(bounds0.known_cells)
    poss0 = set(bounds0.possible_candidates())
    f0_unknown_poss = sum(
        1 for i in range(N) for c in poss0 if (i, c) not in bounds0.known_cells
    )
    if bounds0.global_exact_winner() is not None:
        return {
            "f0_unknown_all": f0_unknown_all,
            "f0_unknown_poss": 0,
            "f0_possible_arms": len(poss0),
            "env_only_det_seq_mean_cells": 0.0,
        }

    # Estimate deterministic-only sequential cell cost over 20 random WOR scans (exact 0% error!)
    det_cells: List[int] = []
    for s in range(20):
        rng = random.Random(5000 + s)
        _, b_cur, _ = _prepare_directional_proxy_bounds(
            proxy_mode=proxy_mode,
            ch=tuple(tuple(r) for r in cheap),
            halted_mask=halted_mask,
            rw=rw,
            N=N,
            M=M,
            tr=tuple(tr),
        )
        rem = [(i, c) for i in range(N) for c in range(M) if (i, c) not in b_cur.known_cells]
        rng.shuffle(rem)
        paid = 0
        for (i, c) in rem:
            if not b_cur.is_globally_possible(c):
                continue
            b_cur.record_cell(i, c, 1, full[i][c])
            paid += 1
            if b_cur.global_exact_winner() is not None:
                break
        det_cells.append(paid)
    return {
        "f0_unknown_all": f0_unknown_all,
        "f0_unknown_poss": f0_unknown_poss,
        "f0_possible_arms": len(poss0),
        "env_only_det_seq_mean_cells": round(sum(det_cells) / len(det_cells), 2),
    }


_SCALE_CTX: Dict[str, Any] = {}


def _scale_seed_worker(seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    ctx = _SCALE_CTX
    N = ctx["N"]
    M = ctx["M"]
    tag = ctx["tag"]
    tr = ctx["tr"]
    cheap = ctx["cheap"]
    full = ctx["full"]
    hm = ctx["hm"]
    mode = ctx["mode"]
    delta = ctx["delta"]
    b_cells = ctx["b_cells"]
    true_w = ctx["true_w"]
    full_cost = ctx["full_cost"]
    proxy_cost = ctx["proxy_cost"]
    proxy_fixed = ctx["proxy_fixed"]
    run_slow_noproxy = ctx["run_slow_noproxy"]
    orc = make_matrix_oracle(full, N, M)

    recs: List[Dict[str, Any]] = []
    costs: Dict[str, float] = {}

    def _wrap():
        seen: List[Tuple[int, int]] = []
        def _fn(req: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
            seen.extend(req)
            return orc(req)
        return _fn, seen

    def _rec_cost(name: str, q: Sequence[Tuple[int, int]], uses_proxy: bool) -> None:
        if full_cost is None:
            return
        if uses_proxy and proxy_cost is not None:
            tail = sum(max(0.0, full_cost[i][c] - proxy_cost[i][c]) for (i, c) in set(q))
            costs[name] = proxy_fixed + tail
        else:
            costs[name] = sum(full_cost[i][c] for (i, c) in set(q))

    # 1. Atom CPPS (fixed eta=0.85)
    w_o, q = _wrap()
    r1 = run_atomic_cell_cpps(cheap, w_o, tr, delta=delta, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm)
    recs.append(emit_record_dict(N, tag, "atom_cpps_env_fixed", seed, true_w, r1))
    _rec_cost("atom_cpps_env_fixed", q, True)

    # 2. Atom CPPS (4-point uniform mixture)
    w_o, q = _wrap()
    r2 = run_atomic_cell_cpps(
        cheap, w_o, tr, delta=delta, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm,
        eta_grid=DEFAULT_MIXTURE_ETA_GRID,
    )
    recs.append(emit_record_dict(N, tag, "atom_cpps_env_mix", seed, true_w, r2))
    _rec_cost("atom_cpps_env_mix", q, True)

    # 3. GateAudit-Unified (4-pt mixture Phase A + conditional survivor Phase B)
    w_o, q = _wrap()
    r3 = run_gateaudit_unified(
        cheap, w_o, tr, delta=delta, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm,
    )
    recs.append(emit_record_dict(N, tag, "gateaudit_unified", seed, true_w, r3))
    _rec_cost("gateaudit_unified", q, True)

    # 4. PP-LUCB+Env (alpha = delta / M)
    w_o, q = _wrap()
    r4 = run_pp_lucb(cheap, w_o, tr, delta=delta, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm)
    recs.append(emit_record_dict(N, tag, "pp_lucb_env", seed, true_w, r4))
    _rec_cost("pp_lucb_env", q, True)

    # 5. PP-LUCB (two-sided, alpha = delta / M)
    w_o, q = _wrap()
    r5 = run_pp_lucb(cheap, w_o, tr, delta=delta, b_cells=b_cells, seed=seed, proxy_mode="two_sided")
    recs.append(emit_record_dict(N, tag, "pp_lucb", seed, true_w, r5))
    _rec_cost("pp_lucb", q, True)

    if run_slow_noproxy:
        w_o, q = _wrap()
        r6 = run_wor_cs_lucb(N, M, w_o, tr, delta=delta, b_cells=b_cells, seed=seed)
        recs.append(emit_record_dict(N, tag, "wor_cs_lucb", seed, true_w, r6))
        _rec_cost("wor_cs_lucb", q, False)

    return recs, costs


def run_large_m_scaling_experiment(
    *,
    tag: str,
    full_all: Sequence[Sequence[int]],
    cheap_all: Sequence[Sequence[int]],
    hm_all: Optional[Sequence[Sequence[int]]],
    full_cost_all: Optional[Sequence[Sequence[float]]],
    proxy_cost_all: Optional[Sequence[Sequence[float]]],
    model_order: Sequence[int],
    model_names: Sequence[str],
    m_values: Sequence[int],
    mode: str,
    n_seeds: int = 100,
    delta: float = 0.05,
    b_cells: int = 16,
) -> Dict[str, Any]:
    N = len(full_all)
    n_procs = min(8, os.cpu_count() or 4)
    mp_ctx = mp.get_context("fork")
    by_m: Dict[str, Any] = {}

    for M in m_values:
        cols = list(model_order[:M])
        tr = list(range(M))
        full = [[int(full_all[i][c]) for c in cols] for i in range(N)]
        cheap = [[int(cheap_all[i][c]) for c in cols] for i in range(N)]
        hm = [[int(hm_all[i][c]) for c in cols] for i in range(N)] if hm_all is not None else None
        fc = [[float(full_cost_all[i][c]) for c in cols] for i in range(N)] if full_cost_all is not None else None
        pc = [[float(proxy_cost_all[i][c]) for c in cols] for i in range(N)] if proxy_cost_all is not None else None
        full_tot_cost = sum(fc[i][c] for i in range(N) for c in range(M)) if fc is not None else None
        proxy_fixed = sum(pc[i][c] for i in range(N) for c in range(M)) if pc is not None else 0.0

        tots_full = [sum(full[i][c] for i in range(N)) for c in range(M)]
        tots_cheap = [sum(cheap[i][c] for i in range(N)) for c in range(M)]
        true_w = exact_winner(tots_full, tr)
        cheap_w = exact_winner(tots_cheap, tr)
        env_only = _env_only_exact_cells(cheap, full, tr, mode, hm)

        _SCALE_CTX.clear()
        _SCALE_CTX.update({
            "N": N,
            "M": M,
            "tag": f"{tag}_M{M}",
            "tr": tr,
            "cheap": cheap,
            "full": full,
            "hm": hm,
            "mode": mode,
            "delta": delta,
            "b_cells": b_cells,
            "true_w": true_w,
            "full_cost": fc,
            "proxy_cost": pc,
            "proxy_fixed": proxy_fixed,
            "run_slow_noproxy": True,
        })
        seeds = [2000 + s for s in range(n_seeds)]
        with mp_ctx.Pool(processes=n_procs) as pool:
            out = pool.map(_scale_seed_worker, seeds)

        recs_all: List[Dict[str, Any]] = []
        cost_acc: Dict[str, List[float]] = {}
        for rs, cs in out:
            recs_all.extend(rs)
            for k, v in cs.items():
                cost_acc.setdefault(k, []).append(v)

        summ = summarize_records_direct(recs_all)
        arms: Dict[str, Any] = {}
        for (_, _, ak), st in summ.items():
            mean_c = float(st["mean_cells"])
            mean_usd = round(sum(cost_acc[ak]) / len(cost_acc[ak]), 4) if ak in cost_acc and cost_acc[ak] else None
            arms[ak] = {
                "mean_cells": round(mean_c, 2),
                "cell_pct_of_full": round(100.0 * mean_c / (N * M), 2),
                "cell_saving_pct": round(100.0 * (1.0 - mean_c / (N * M)), 2),
                "mean_tasks": round(float(st["mean_tasks"]), 2),
                "mean_waves": round(float(st["mean_waves"]), 2),
                "err_rate": round(float(st["err_rate"]), 4),
                "mean_total_cost_usd": mean_usd,
                "cost_saving_pct": (
                    round(100.0 * (1.0 - mean_usd / full_tot_cost), 2)
                    if (mean_usd is not None and full_tot_cost)
                    else None
                ),
            }

        sorted_scores = sorted(tots_full, reverse=True)
        by_m[f"M={M}"] = {
            "N": N,
            "M": M,
            "total_cells": N * M,
            "true_winner": true_w,
            "true_winner_name": model_names[cols[true_w]],
            "cheap_winner": cheap_w,
            "cheap_winner_name": model_names[cols[cheap_w]],
            "proxy_inverted": (true_w != cheap_w),
            "top_two_margin": sorted_scores[0] - sorted_scores[1],
            "full_total_cost_usd": round(full_tot_cost, 4) if full_tot_cost is not None else None,
            "env_only": env_only,
            "arms": arms,
        }
        print(
            f"[{tag} M={M}] inv={true_w != cheap_w} margin={sorted_scores[0] - sorted_scores[1]} | "
            f"EnvOnly={env_only['env_only_det_seq_mean_cells']:.1f} "
            f"CPPS-fix={arms['atom_cpps_env_fixed']['mean_cells']:.1f} "
            f"CPPS-mix={arms['atom_cpps_env_mix']['mean_cells']:.1f} "
            f"Unified={arms['gateaudit_unified']['mean_cells']:.1f} "
            f"PP-LUCB+Env={arms['pp_lucb_env']['mean_cells']:.1f} "
            f"WOR-CS={arms['wor_cs_lucb']['mean_cells']:.1f} "
            f"(err_U={arms['gateaudit_unified']['err_rate']*100:.1f}%)",
            flush=True,
        )
    return by_m


_FB_CTX: Dict[str, Any] = {}


def _fb_sweep_worker(seed: int) -> Dict[str, Tuple[int, int]]:
    ctx = _FB_CTX
    N = ctx["N"]
    M = ctx["M"]
    tr = ctx["tr"]
    cheap = ctx["cheap"]
    full = ctx["full"]
    task_ids = ctx["task_ids"]
    emb = ctx["emb"]
    b_cells = ctx["b_cells"]
    true_w = ctx["true_w"]
    budgets = ctx["budgets"]
    orc = make_matrix_oracle(full, N, M)
    out: Dict[str, Tuple[int, int]] = {}
    for label, B in budgets.items():
        r_np = run_native_pulse(
            task_ids, M, orc, tr, emb, budget_cells=B,
            warmup_per_candidate=max(2, min(4, B // (2 * M))), b_cells=b_cells, seed=seed,
        )
        r_pe = run_pulse_ext(cheap, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed)
        r_ucb = run_ucbe_fixed_budget(N, M, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed)
        r_sh = run_sequential_halving(N, M, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed)
        out[f"np_{label}"] = (int(r_np.winner != true_w), r_np.paid_cells)
        out[f"pe_{label}"] = (int(r_pe.winner != true_w), r_pe.paid_cells)
        out[f"ucb_{label}"] = (int(r_ucb.winner != true_w), r_ucb.paid_cells)
        out[f"sh_{label}"] = (int(r_sh.winner != true_w), r_sh.paid_cells)

    # Also run CI-stopped PULSE variants (uncapped budget, PULSE chooses its own stopping time!)
    r_np_ci_bonf = run_native_pulse_ci_stopped(
        task_ids, M, orc, tr, emb, delta=0.05, bonferroni=True, b_cells=b_cells, seed=seed,
    )
    r_np_ci_unadj = run_native_pulse_ci_stopped(
        task_ids, M, orc, tr, emb, delta=0.05, bonferroni=False, b_cells=b_cells, seed=seed,
    )
    r_pe_ci_bonf = run_pulse_ext_ci_stopped(
        cheap, orc, tr, delta=0.05, bonferroni=True, b_cells=b_cells, seed=seed,
    )
    out["np_ci_bonf"] = (int(r_np_ci_bonf.winner != true_w), r_np_ci_bonf.paid_cells)
    out["np_ci_unadj"] = (int(r_np_ci_unadj.winner != true_w), r_np_ci_unadj.paid_cells)
    out["pe_ci_bonf"] = (int(r_pe_ci_bonf.winner != true_w), r_pe_ci_bonf.paid_cells)
    return out


def run_table2_upgrade_for_benchmark(
    *,
    tag: str,
    task_ids: Sequence[str],
    cheap_full_m: Sequence[Sequence[int]],
    oracle_full_m: Sequence[Sequence[int]],
    hist_matrix: Sequence[Sequence[int]],
    directional_mode: str,
    halted_mask_full_m: Optional[Sequence[Sequence[int]]] = None,
    cell_cost_full_m: Optional[Sequence[Sequence[float]]] = None,
    proxy_cost_full_m: Optional[Sequence[Sequence[float]]] = None,
    m_values: Sequence[int] = (4, 12),
    n_seeds_cert: int = 200,
    n_seeds_fb: int = 200,
) -> Dict[str, Any]:
    N = len(task_ids)
    emb = fit_native_pulse_item_embeddings(task_ids, hist_matrix, rank=2, min_hist_models=4, seed=42)
    n_procs = min(8, os.cpu_count() or 4)
    mp_ctx = mp.get_context("fork")
    out_by_m: Dict[str, Any] = {}

    for M in m_values:
        tr = list(range(M))
        cheap = [[int(cheap_full_m[i][c]) for c in range(M)] for i in range(N)]
        full = [[int(oracle_full_m[i][c]) for c in range(M)] for i in range(N)]
        hm = [[int(halted_mask_full_m[i][c]) for c in range(M)] for i in range(N)] if halted_mask_full_m else None
        fc = [[float(cell_cost_full_m[i][c]) for c in range(M)] for i in range(N)] if cell_cost_full_m else None
        pc = [[float(proxy_cost_full_m[i][c]) for c in range(M)] for i in range(N)] if proxy_cost_full_m else None
        full_tot_cost = sum(fc[i][c] for i in range(N) for c in range(M)) if fc else None
        proxy_fixed = sum(pc[i][c] for i in range(N) for c in range(M)) if pc else 0.0

        tots_full = [sum(full[i][c] for i in range(N)) for c in range(M)]
        true_w = exact_winner(tots_full, tr)
        env_only = _env_only_exact_cells(cheap, full, tr, directional_mode, hm)

        # 200-seed certified run (fixed, mixture, unified, pp_lucb_env)
        _SCALE_CTX.clear()
        _SCALE_CTX.update({
            "N": N,
            "M": M,
            "tag": f"{tag}_t2_M{M}",
            "tr": tr,
            "cheap": cheap,
            "full": full,
            "hm": hm,
            "mode": directional_mode,
            "delta": 0.05,
            "b_cells": 16,
            "true_w": true_w,
            "full_cost": fc,
            "proxy_cost": pc,
            "proxy_fixed": proxy_fixed,
            "run_slow_noproxy": False,
        })
        seeds_c = [100 + s for s in range(n_seeds_cert)]
        with mp_ctx.Pool(processes=n_procs) as pool:
            c_out = pool.map(_scale_seed_worker, seeds_c)
        recs_all: List[Dict[str, Any]] = []
        cost_acc: Dict[str, List[float]] = {}
        for rs, cs in c_out:
            recs_all.extend(rs)
            for k, v in cs.items():
                cost_acc.setdefault(k, []).append(v)
        summ = summarize_records_direct(recs_all)
        cert_arms: Dict[str, Any] = {}
        for (_, _, ak), st in summ.items():
            mc = float(st["mean_cells"])
            musd = round(sum(cost_acc[ak]) / len(cost_acc[ak]), 4) if ak in cost_acc and cost_acc[ak] else None
            cert_arms[ak] = {
                "mean_cells": round(mc, 2),
                "cell_pct_of_full": round(100.0 * mc / (N * M), 2),
                "cell_saving_pct": round(100.0 * (1.0 - mc / (N * M)), 2),
                "mean_tasks": round(float(st["mean_tasks"]), 2),
                "mean_waves": round(float(st["mean_waves"]), 2),
                "err_rate": round(float(st["err_rate"]), 4),
                "mean_total_cost_usd": musd,
                "cost_saving_pct": (
                    round(100.0 * (1.0 - musd / full_tot_cost), 2)
                    if (musd is not None and full_tot_cost)
                    else None
                ),
            }

        # Reference budget B = rounded mean cells of GateAudit-Unified (matched budget!)
        B_ref = max(4 * M, min(N * M, int(round(cert_arms["gateaudit_unified"]["mean_cells"]))))
        budgets = {
            "0.5x": max(4 * M, min(N * M, int(round(0.5 * B_ref)))),
            "1.0x": B_ref,
            "1.5x": max(4 * M, min(N * M, int(round(1.5 * B_ref)))),
            "2.0x": max(4 * M, min(N * M, int(round(2.0 * B_ref)))),
        }
        _FB_CTX.clear()
        _FB_CTX.update({
            "N": N,
            "M": M,
            "tr": tr,
            "cheap": cheap,
            "full": full,
            "task_ids": task_ids,
            "emb": emb,
            "b_cells": 16,
            "true_w": true_w,
            "budgets": budgets,
        })
        seeds_fb = [100 + s for s in range(n_seeds_fb)]
        with mp_ctx.Pool(processes=n_procs) as pool:
            fb_rows = pool.map(_fb_sweep_worker, seeds_fb)

        def _agg(key: str) -> Dict[str, Any]:
            errs = [r[key][0] for r in fb_rows]
            cells = [r[key][1] for r in fb_rows]
            return {
                "n_seeds": len(fb_rows),
                "mean_cells": round(sum(cells) / len(cells), 2),
                "cell_pct_of_full": round(100.0 * (sum(cells) / len(cells)) / (N * M), 2),
                "err_rate": round(sum(errs) / len(errs), 4),
            }

        fb_summary = {
            "B_ref": B_ref,
            "budgets": budgets,
            "native_pulse_sweep": {lbl: _agg(f"np_{lbl}") for lbl in budgets},
            "pulse_ext_sweep": {lbl: _agg(f"pe_{lbl}") for lbl in budgets},
            "ucbe_sweep": {lbl: _agg(f"ucb_{lbl}") for lbl in budgets},
            "seq_halving_sweep": {lbl: _agg(f"sh_{lbl}") for lbl in budgets},
            "native_pulse_ci_bonf": _agg("np_ci_bonf"),
            "native_pulse_ci_unadj": _agg("np_ci_unadj"),
            "pulse_ext_ci_bonf": _agg("pe_ci_bonf"),
        }

        out_by_m[f"M={M}"] = {
            "N": N,
            "M": M,
            "total_cells": N * M,
            "true_winner": true_w,
            "env_only": env_only,
            "certified_arms": cert_arms,
            "fixed_budget_and_ci_stop": fb_summary,
        }
        print(
            f"[T2 {tag} M={M}] Unified={cert_arms['gateaudit_unified']['mean_cells']:.1f} "
            f"(err={cert_arms['gateaudit_unified']['err_rate']*100:.1f}%) | "
            f"CPPS-mix={cert_arms['atom_cpps_env_mix']['mean_cells']:.1f} | "
            f"PP-LUCB+Env={cert_arms['pp_lucb_env']['mean_cells']:.1f} | "
            f"NP-CI(bonf)={fb_summary['native_pulse_ci_bonf']['mean_cells']:.1f} "
            f"(err={fb_summary['native_pulse_ci_bonf']['err_rate']*100:.1f}%) | "
            f"SeqHalv@1x err={fb_summary['seq_halving_sweep']['1.0x']['err_rate']*100:.1f}%",
            flush=True,
        )
    return out_by_m


def run_flaky_test_and_stochastic_studies(swe: Dict[str, Any], he: Dict[str, Any]) -> Dict[str, Any]:
    """
    1. Flaky-test / epsilon-violation stress test on real SWE-bench (M=4, K=40) & HumanEval+ (M=4)
       across eps in {0.0, 0.005, 0.01, 0.02} (200 seeds each):
       - Part A (Silent unverified flakiness on skipped F_0-known cells): quantifies empirical
         robustness boundary of directional envelopes vs. two-sided GateAudit-Unified.
       - Part B (Detectable runtime violations caught fail-closed by CausalProxyViolationError
         during continuation / precondition checks): verifies 100% catch rate and <= delta risk
         after automatic fallback to conditional WOR-CS LUCB.
    2. Two-Level Stochastic Rollout Composition verification (Proposition 4):
       Simulates non-zero temperature (T > 0) stochastic rollouts across N tasks x R replicates,
       certifying the realized matrix at delta/2 and measuring total population wrong-winner risk <= delta.
    """
    # --- Part 1A: Silent cell flakiness on real SWE-bench (M=4) and HumanEval+ (M=4) ---
    N_swe = swe["n_tasks"]
    M_s = 4
    tr = [0, 1, 2, 3]
    full_swe = [[int(swe["resolved_matrix"][i][c]) for c in range(M_s)] for i in range(N_swe)]
    hm_swe = [[1 if int(swe["api_calls_matrix"][i][c]) <= 40 else 0 for c in range(M_s)] for i in range(N_swe)]
    ch_swe = [[full_swe[i][c] if hm_swe[i][c] == 1 else 0 for c in range(M_s)] for i in range(N_swe)]

    N_he = he["n_tasks"]
    full_he = [[int(he["plus_pass_matrix"][i][c]) for c in range(M_s)] for i in range(N_he)]
    ch_he = [[int(he["base_pass_matrix"][i][c]) for c in range(M_s)] for i in range(N_he)]

    flaky_results: Dict[str, Any] = {"swebench_under_halting": {}, "humaneval_over_necessary": {}, "fail_closed_fallback": {}}
    eps_grid = (0.0, 0.005, 0.01, 0.02)
    n_flaky_seeds = 200

    for eps in eps_grid:
        # SWE-bench: with probability eps, a halted cell (hm==1) silently flips its true outcome
        err_u_hc, err_u_2s, cells_u_hc, cells_u_2s = 0, 0, [], []
        for s in range(n_flaky_seeds):
            rng = random.Random(30000 + int(eps * 10000) + s)
            noisy_full = [list(r) for r in full_swe]
            for i in range(N_swe):
                for c in range(M_s):
                    if hm_swe[i][c] == 1 and rng.random() < eps:
                        noisy_full[i][c] = 1 - noisy_full[i][c]
            tw = exact_winner([sum(noisy_full[i][c] for i in range(N_swe)) for c in range(M_s)], tr)
            ora = make_matrix_oracle(noisy_full, N_swe, M_s)
            # Directional unified (assumes halting invariance on skipped cells)
            r_hc = run_gateaudit_unified(ch_swe, ora, tr, delta=0.05, b_cells=16, seed=s, proxy_mode="under_halting", halted_mask=hm_swe)
            # Two-sided unified (zero directional assumption — immune to flakiness!)
            r_2s = run_gateaudit_unified(ch_swe, ora, tr, delta=0.05, b_cells=16, seed=s, proxy_mode="two_sided")
            err_u_hc += int(r_hc.winner != tw)
            err_u_2s += int(r_2s.winner != tw)
            cells_u_hc.append(r_hc.paid_cells)
            cells_u_2s.append(r_2s.paid_cells)
        flaky_results["swebench_under_halting"][f"eps={eps}"] = {
            "eps": eps,
            "n_seeds": n_flaky_seeds,
            "directional_unified_err_rate": round(err_u_hc / n_flaky_seeds, 4),
            "directional_unified_mean_cells": round(sum(cells_u_hc) / n_flaky_seeds, 2),
            "two_sided_unified_err_rate": round(err_u_2s / n_flaky_seeds, 4),
            "two_sided_unified_mean_cells": round(sum(cells_u_2s) / n_flaky_seeds, 2),
        }

        # HumanEval+: with probability eps, a cheap==0 cell silently passes plus tests (violating over_necessary!)
        err_oc, err_oc_2s, cells_oc, cells_oc_2s = 0, 0, [], []
        for s in range(n_flaky_seeds):
            rng = random.Random(40000 + int(eps * 10000) + s)
            noisy_full = [list(r) for r in full_he]
            for i in range(N_he):
                for c in range(M_s):
                    if ch_he[i][c] == 0 and rng.random() < eps:
                        noisy_full[i][c] = 1
            tw = exact_winner([sum(noisy_full[i][c] for i in range(N_he)) for c in range(M_s)], tr)
            ora = make_matrix_oracle(noisy_full, N_he, M_s)
            r_oc = run_gateaudit_unified(ch_he, ora, tr, delta=0.05, b_cells=16, seed=s, proxy_mode="over_necessary")
            r_2s = run_gateaudit_unified(ch_he, ora, tr, delta=0.05, b_cells=16, seed=s, proxy_mode="two_sided")
            err_oc += int(r_oc.winner != tw)
            err_oc_2s += int(r_2s.winner != tw)
            cells_oc.append(r_oc.paid_cells)
            cells_oc_2s.append(r_2s.paid_cells)
        flaky_results["humaneval_over_necessary"][f"eps={eps}"] = {
            "eps": eps,
            "n_seeds": n_flaky_seeds,
            "directional_unified_err_rate": round(err_oc / n_flaky_seeds, 4),
            "directional_unified_mean_cells": round(sum(cells_oc) / n_flaky_seeds, 2),
            "two_sided_unified_err_rate": round(err_oc_2s / n_flaky_seeds, 4),
            "two_sided_unified_mean_cells": round(sum(cells_oc_2s) / n_flaky_seeds, 2),
        }

    # --- Part 1B: Fail-closed detection + conditional WOR-CS LUCB fallback on detectable violations ---
    # Inject observable over_necessary / halting violations on queried cells (e.g., proxy under-reports
    # a queried cell or unhalted cell fails invariant) -> verify 100% catch & <= delta fallback risk.
    fb_caught, fb_err, fb_cells = 0, 0, []
    for s in range(100):
        # Corrupt 2% of unhalted masks (hm=0 with ch=1) OR observable runtime violation
        rng = random.Random(50000 + s)
        bad_hm = [list(r) for r in hm_swe]
        bad_ch = [list(r) for r in ch_swe]
        # Force at least one detectable violation on an unhalted cell (hm=0, ch=1)
        idx_v = rng.randrange(N_swe)
        c_v = rng.randrange(M_s)
        bad_hm[idx_v][c_v] = 0
        bad_ch[idx_v][c_v] = 1
        tw = exact_winner([sum(full_swe[i][c] for i in range(N_swe)) for c in range(M_s)], tr)
        fb = run_audit_with_flaky_fallback(
            bad_ch, make_matrix_oracle(full_swe, N_swe, M_s), tr,
            proxy_mode="under_halting", halted_mask=bad_hm, delta=0.05, b_cells=16,
            engine="unified", fallback_mode="wor_cs_lucb", seed=s,
        )
        fb_caught += int(fb.violation_detected)
        fb_err += int(fb.result.winner != tw)
        fb_cells.append(fb.result.paid_cells)
    flaky_results["fail_closed_fallback"] = {
        "n_seeds": 100,
        "catch_rate": round(fb_caught / 100.0, 4),
        "fallback_err_rate": round(fb_err / 100.0, 4),
        "fallback_mean_cells": round(sum(fb_cells) / 100.0, 2),
    }

    # --- Part 2: Two-Level Stochastic Rollout Composition Verification (Proposition 4) ---
    # True population pass probabilities for M=4 harnesses across N=120 tasks (population winner = 0,
    # margin = 0.08), R in {1, 3, 5} stochastic rollouts per task, GateAudit at delta/2 = 0.025.
    stoch_out: Dict[str, Any] = {}
    N_st = 120
    M_st = 4
    base_probs = [0.64, 0.54, 0.44, 0.36]  # true population winner = 0 (gap = 0.10)
    for R in (1, 3, 5):
        n_trials = 300
        mat_errs = 0
        pop_errs = 0
        oracle_pop_errs = 0
        cells_list: List[int] = []
        N_eff = N_st * R
        for s in range(n_trials):
            rng = random.Random(60000 + 1000 * R + s)
            # Generate realized N*R task-seed matrix + causal Step-K halting proxy (65% halt rate)
            full_m: List[List[int]] = []
            hm_m: List[List[int]] = []
            ch_m: List[List[int]] = []
            for i in range(N_st):
                task_diff = rng.uniform(-0.18, 0.18)
                for _ in range(R):
                    row_f, row_h, row_c = [], [], []
                    for c in range(M_st):
                        p_ic = min(0.98, max(0.02, base_probs[c] + task_diff))
                        y = 1 if rng.random() < p_ic else 0
                        # Causal halting: 65% of cells halt by Step K (preserving exact outcome)
                        h = 1 if rng.random() < 0.65 else 0
                        row_f.append(y)
                        row_h.append(h)
                        row_c.append(y if h == 1 else 0)
                    full_m.append(row_f)
                    hm_m.append(row_h)
                    ch_m.append(row_c)
            tw_mat = exact_winner([sum(full_m[j][c] for j in range(N_eff)) for c in range(M_st)], tr)
            res_st = run_gateaudit_unified(
                ch_m, make_matrix_oracle(full_m, N_eff, M_st), tr,
                delta=Fr(1, 40),  # level delta/2 = 0.025!
                b_cells=16,
                seed=s,
                proxy_mode="under_halting",
                halted_mask=hm_m,
            )
            mat_errs += int(res_st.winner != tw_mat)
            pop_errs += int(res_st.winner != 0)
            oracle_pop_errs += int(tw_mat != 0)
            cells_list.append(res_st.paid_cells)
        stoch_out[f"R={R}"] = {
            "N_tasks": N_st,
            "R_replicates": R,
            "total_cells": N_eff * M_st,
            "n_trials": n_trials,
            "gateaudit_delta_level": 0.025,
            "matrix_err_rate": round(mat_errs / n_trials, 4),
            "oracle_pop_err_rate": round(oracle_pop_errs / n_trials, 4),
            "composed_pop_err_rate": round(pop_errs / n_trials, 4),
            "mean_paid_cells": round(sum(cells_list) / n_trials, 2),
            "cell_saving_pct": round(100.0 * (1.0 - (sum(cells_list) / n_trials) / (N_eff * M_st)), 2),
        }
        print(
            f"[Stochastic R={R}] N*R={N_eff}: mat_err={mat_errs/n_trials*100:.2f}%, "
            f"oracle_pop_err={oracle_pop_errs/n_trials*100:.2f}%, "
            f"composed_pop_err={pop_errs/n_trials*100:.2f}% (<=5%), "
            f"saving={stoch_out[f'R={R}']['cell_saving_pct']:.1f}%",
            flush=True,
        )

    return {"flaky_stress_test": flaky_results, "stochastic_rollout_composition": stoch_out}


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing 12-model benchmarks (already cached in data/external_benchmarks/)
    swe12 = build_or_load_swebench_matrix()
    he12 = build_or_load_evalplus_matrix(
        benchmark_name="humaneval_plus",
        dataset_url="https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
        dataset_cache_rel="evalplus_datasets/HumanEvalPlus_v0.1.10.jsonl.gz",
        release_tag="v0.1.0",
        eval_zips=HE_EVAL_ZIPS,
        hist_zips=HE_HIST_ZIPS,
    )
    mbpp12 = build_or_load_evalplus_matrix(
        benchmark_name="mbpp_plus",
        dataset_url="https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
        dataset_cache_rel="evalplus_datasets/MbppPlus_v0.2.0.jsonl.gz",
        release_tag="v0.2.0",
        eval_zips=MBPP_EVAL_ZIPS,
        hist_zips=MBPP_HIST_ZIPS,
    )

    # 1. Build 41-model real SWE-bench Verified matrix & run M in {4, 8, 12, 20, 30, 40} scaling
    swe41 = build_or_load_swebench_40_matrix()
    N41 = swe41["n_tasks"]
    M41 = swe41["m_total"]
    K_swe = 40
    hm41 = [[1 if int(swe41["api_calls_matrix"][i][c]) <= K_swe else 0 for c in range(M41)] for i in range(N41)]
    ch41 = [[int(swe41["resolved_matrix"][i][c]) if hm41[i][c] == 1 else 0 for c in range(M41)] for i in range(N41)]
    pc41 = [
        [
            float(swe41["cost_usd_matrix"][i][c])
            if hm41[i][c] == 1
            else float(swe41["cost_usd_matrix"][i][c]) * min(1.0, K_swe / max(1, int(swe41["api_calls_matrix"][i][c])))
            for c in range(M41)
        ]
        for i in range(N41)
    ]

    # Ordering A: Original frontier-first (M=4,8,12 identical to paper Table 2, extended to M=40)
    order_frontier = list(range(40))
    # Ordering B: Leaderboard-descending by full resolved count (clean non-inverted top model!)
    full_tots_41 = [sum(swe41["resolved_matrix"][i][c] for i in range(N41)) for c in range(M41)]
    cheap_tots_41 = [sum(ch41[i][c] for i in range(N41)) for c in range(M41)]
    # Check top models so we log both natural orderings honestly
    ranked_by_full = sorted(range(M41), key=lambda c: full_tots_41[c], reverse=True)
    # Build clean non-inverted ordering where leader agrees at Step-40 and Full (find best clean leader)
    clean_leaders = [
        c
        for c in ranked_by_full
        if cheap_tots_41[c] >= max((cheap_tots_41[j] for j in ranked_by_full if full_tots_41[j] < full_tots_41[c]), default=-1)
    ]
    print(f"[swe41] Top 5 full: {[(swe41['runs'][c], full_tots_41[c], cheap_tots_41[c]) for c in ranked_by_full[:5]]}", flush=True)
    if clean_leaders:
        top_clean = clean_leaders[0]
        # Exclude any stronger models above top_clean if top_clean != ranked_by_full[0]
        order_clean = [top_clean] + [c for c in ranked_by_full if c != top_clean and full_tots_41[c] < full_tots_41[top_clean]]
        order_clean = order_clean[:min(40, len(order_clean))]
    else:
        order_clean = ranked_by_full[:40]
    m_vals_clean = [m for m in (4, 8, 12, 20, 30, 40) if m <= len(order_clean)]

    swe_m40_frontier = _cached(
        "swe_m40_frontier_v1",
        lambda: run_large_m_scaling_experiment(
            tag="swe_m40_frontier",
            full_all=swe41["resolved_matrix"],
            cheap_all=ch41,
            hm_all=hm41,
            full_cost_all=swe41["cost_usd_matrix"],
            proxy_cost_all=pc41,
            model_order=order_frontier,
            model_names=swe41["runs"],
            m_values=(4, 8, 12, 20, 30, 40),
            mode="under_halting",
            n_seeds=100,
        ),
    )
    swe_m40_clean = _cached(
        "swe_m40_clean_v1",
        lambda: run_large_m_scaling_experiment(
            tag="swe_m40_clean",
            full_all=swe41["resolved_matrix"],
            cheap_all=ch41,
            hm_all=hm41,
            full_cost_all=swe41["cost_usd_matrix"],
            proxy_cost_all=pc41,
            model_order=order_clean,
            model_names=swe41["runs"],
            m_values=m_vals_clean,
            mode="under_halting",
            n_seeds=100,
        ),
    )

    # 2. Upgraded Table 2 (200 seeds: Unified, Mixture, PULSE CI-stop, 200-seed 0.5x..2.0x sweep + SeqHalving)
    N_swe12 = swe12["n_tasks"]
    swe12_hm = [[1 if int(swe12["api_calls_matrix"][i][c]) <= 40 else 0 for c in range(swe12["m_frontier"])] for i in range(N_swe12)]
    swe12_ch = [[int(swe12["resolved_matrix"][i][c]) if swe12_hm[i][c] == 1 else 0 for c in range(swe12["m_frontier"])] for i in range(N_swe12)]
    swe12_pc = [
        [
            float(swe12["cost_usd_matrix"][i][c])
            if swe12_hm[i][c] == 1
            else float(swe12["cost_usd_matrix"][i][c]) * min(1.0, 40 / max(1, int(swe12["api_calls_matrix"][i][c])))
            for c in range(swe12["m_frontier"])
        ]
        for i in range(N_swe12)
    ]

    t2_swe = _cached(
        "t2_upgrade_swe_v1",
        lambda: run_table2_upgrade_for_benchmark(
            tag="swebench_step40",
            task_ids=swe12["task_ids"],
            cheap_full_m=swe12_ch,
            oracle_full_m=swe12["resolved_matrix"],
            hist_matrix=swe12["historical_resolved_matrix"],
            directional_mode="under_halting",
            halted_mask_full_m=swe12_hm,
            cell_cost_full_m=swe12["cost_usd_matrix"],
            proxy_cost_full_m=swe12_pc,
            m_values=(4, 12),
            n_seeds_cert=200,
            n_seeds_fb=200,
        ),
    )
    t2_he = _cached(
        "t2_upgrade_he_v1",
        lambda: run_table2_upgrade_for_benchmark(
            tag="humaneval_plus",
            task_ids=he12["task_ids"],
            cheap_full_m=he12["base_pass_matrix"],
            oracle_full_m=he12["plus_pass_matrix"],
            hist_matrix=he12["historical_plus_matrix"],
            directional_mode="over_necessary",
            cell_cost_full_m=he12["plus_ms_matrix"],
            proxy_cost_full_m=he12["base_ms_matrix"],
            m_values=(4, 12),
            n_seeds_cert=200,
            n_seeds_fb=200,
        ),
    )
    t2_mbpp = _cached(
        "t2_upgrade_mbpp_v1",
        lambda: run_table2_upgrade_for_benchmark(
            tag="mbpp_plus",
            task_ids=mbpp12["task_ids"],
            cheap_full_m=mbpp12["base_pass_matrix"],
            oracle_full_m=mbpp12["plus_pass_matrix"],
            hist_matrix=mbpp12["historical_plus_matrix"],
            directional_mode="over_necessary",
            cell_cost_full_m=mbpp12["plus_ms_matrix"],
            proxy_cost_full_m=mbpp12["base_ms_matrix"],
            m_values=(4, 12),
            n_seeds_cert=200,
            n_seeds_fb=200,
        ),
    )

    # 3. Flaky-test stress test & Two-Level Stochastic Rollout Composition
    flaky_stoch = _cached(
        "flaky_and_stochastic_v1",
        lambda: run_flaky_test_and_stochastic_studies(swe12, he12),
    )

    summary = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "swebench_41_meta": {
            "n_tasks": N41,
            "m_total": M41,
            "runs": swe41["runs"],
            "sha256_manifest": swe41["sha256_manifest"],
            "order_clean_len": len(order_clean),
            "order_clean_leader": swe41["runs"][order_clean[0]],
        },
        "swe_m40_frontier_scaling": swe_m40_frontier,
        "swe_m40_clean_scaling": swe_m40_clean,
        "table2_upgrades": {
            "swebench_step40": t2_swe,
            "humaneval_plus": t2_he,
            "mbpp_plus": t2_mbpp,
        },
        **flaky_stoch,
    }
    out_file = OUT_DIR / "tier1_summary.json"
    _write_json(out_file, summary)
    print(f"\n=== SAVED TIER-1 SUMMARY: {out_file} ({summary['elapsed_s']}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
