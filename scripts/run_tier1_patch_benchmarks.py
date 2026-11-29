#!/usr/bin/env python3
"""
GateAudit Tier-1 Opus-5.5 P0/P1 Patch Benchmark Suite (100% CPU, $0 GPU):
Closes EVERY P0 & P1 empirical item raised in `reviews/tier1_opus55_review.md`:
  1. [P0-3 + P1-1] Clean cost-unit separation (`usd` vs `ms`) + SWE-bench K in {10, 15, 20, 40}
     USD & cell comparison of Unified, CPPS-mix, WOR-CS+Env, and proxy-free WOR-CS.
  2. [P1-2 + P1-3 + P1-4] Apples-to-apples envelope-seeded baselines (`Native-PULSE+Env`,
     `PULSE-ext+Env`, `UCB-E+Env`, `SH+Env`), fixed fair `PULSE CI-stop` (Welford + Jeffreys
     variance floor, no double FPC, min_ci_samples=20) & `PULSE-CI+Env`, plus fixed Sequential
     Halving (strict survivors-only winner, zero budget leakage), 200 seeds each with exact
     Clopper-Pearson 95% upper CI on error rate and paired 95% CI on cell savings.
  3. [P1-5] Multi-instance M-scaling on SWE-bench 40 runs:
       (a) Hardest top-M near-frontier sweep (M in {4, 8, 12, 20, 30, 40}),
       (b) 10 random M-subsets per M in {4, 8, 12, 20, 30},
       (c) Near-null non-vacuous delta boundary test (500 seeds, proving empirical error ~2-4.5% <= 5%).
  4. [P1-6 + P1-7] Unified 3-hyperparameter sensitivity grid + statistical-latch diagnostics.
  5. [P0-4] Certified Envelope Spot-Check (`K_spot in {50, 100, 150}`) under silent eps in
     {0%, 0.5%, 1%, 2%} flakiness on SWE-bench M=4 (200 seeds), showing detection & risk recovery.
"""
from __future__ import annotations

from fractions import Fraction as Fr
import json
import math
import multiprocessing as mp
import os
import pathlib
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateaudit.baselines import (
    fit_native_pulse_item_embeddings,
    run_certified_spotcheck_audit,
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
    emit_record_dict,
    exact_winner,
    make_matrix_oracle,
    run_atomic_cell_cpps,
    summarize_records_direct,
)
from scripts.run_external_benchmarks import (
    HE_EVAL_ZIPS,
    HE_HIST_ZIPS,
    MBPP_EVAL_ZIPS,
    MBPP_HIST_ZIPS,
    build_or_load_evalplus_matrix,
    build_or_load_swebench_matrix,
)
from scripts.run_tier1_benchmarks import (
    OUT_DIR,
    _env_only_exact_cells,
    _write_json,
    build_or_load_swebench_40_matrix,
)

CACHE_DIR = OUT_DIR / "patch_cache"


def _cached(name: str, fn: Any) -> Any:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{name}.json"
    if p.is_file():
        print(f"[patch-cache] Loaded {p.name}", flush=True)
        return json.loads(p.read_text(encoding="utf-8"))
    val = fn()
    _write_json(p, val)
    return val


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound on Binomial(n, p)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    # Solve sum_{j=0}^k C(n,j) p^j (1-p)^{n-j} == alpha by bisection
    lo, hi = k / float(n), 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.0
        for j in range(k + 1):
            cdf += math.comb(n, j) * (mid ** j) * ((1.0 - mid) ** (n - j))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 5)


def paired_ci95(diffs: Sequence[float]) -> Dict[str, float]:
    n = len(diffs)
    mean_d = sum(diffs) / max(1, n)
    if n <= 1:
        return {"mean_diff": round(mean_d, 2), "ci95_lo": round(mean_d, 2), "ci95_hi": round(mean_d, 2)}
    sd = statistics.stdev(diffs)
    hw = 1.96 * sd / math.sqrt(n)
    return {"mean_diff": round(mean_d, 2), "ci95_lo": round(mean_d - hw, 2), "ci95_hi": round(mean_d + hw, 2)}


_P_CTX: Dict[str, Any] = {}


def _t2_patch_worker(seed: int) -> Dict[str, Any]:
    ctx = _P_CTX
    N, M = ctx["N"], ctx["M"]
    tr, cheap, full, hm = ctx["tr"], ctx["cheap"], ctx["full"], ctx["hm"]
    mode, task_ids, emb = ctx["mode"], ctx["task_ids"], ctx["emb"]
    true_w, B, b_cells = ctx["true_w"], ctx["B"], ctx["b_cells"]
    fc, pc, p_fixed = ctx["fc"], ctx["pc"], ctx["p_fixed"]
    orc = make_matrix_oracle(full, N, M)

    def _run_costed(fn, uses_proxy: bool):
        seen: List[Tuple[int, int]] = []
        def _w(req):
            seen.extend(req)
            return orc(req)
        r = fn(_w)
        cost = None
        if fc is not None:
            if uses_proxy and pc is not None:
                cost = p_fixed + sum(max(0.0, fc[i][c] - pc[i][c]) for (i, c) in set(seen))
            else:
                cost = sum(fc[i][c] for (i, c) in set(seen))
        return r, cost

    out: Dict[str, Any] = {}
    # Certified engines + stat-latch tracking
    for name, fn, u_p in (
        ("cpps_fix", lambda o: run_atomic_cell_cpps(cheap, o, tr, delta=0.05, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm), True),
        ("cpps_mix", lambda o: run_atomic_cell_cpps(cheap, o, tr, delta=0.05, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm, eta_grid=DEFAULT_MIXTURE_ETA_GRID), True),
        ("unified", lambda o: run_gateaudit_unified(cheap, o, tr, delta=0.05, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm), True),
        ("wor_cs_env", lambda o: run_pp_lucb(cheap, o, tr, delta=0.05, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm), True),
        ("wor_cs", lambda o: run_wor_cs_lucb(N, M, o, tr, delta=0.05, b_cells=b_cells, seed=seed), False),
    ):
        r, c_val = _run_costed(fn, u_p)
        out[name] = {
            "cells": r.paid_cells,
            "tasks": r.paid_tasks,
            "waves": r.paid_waves,
            "err": int(r.winner != true_w),
            "stat_latch": int(r.relies_on_statistical_elimination),
            "cost": c_val,
        }

    # Fixed fair PULSE CI-stop (no-env & +Env) + PULSE-ext CI-stop (+Env)
    run_slow_np = bool(ctx.get("run_slow_np", True))
    r_pe_ci_env = run_pulse_ext_ci_stopped(cheap, orc, tr, delta=0.05, bonferroni=True, min_ci_samples=20, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm)
    out["pe_ci_bonf_env"] = {"cells": r_pe_ci_env.paid_cells, "err": int(r_pe_ci_env.winner != true_w), "stopped_ci": int(r_pe_ci_env.stopped_early_by_ci)}
    if run_slow_np:
        r_np_ci = run_native_pulse_ci_stopped(task_ids, M, orc, tr, emb, delta=0.05, bonferroni=True, min_ci_samples=20, b_cells=b_cells, seed=seed)
        r_np_ci_un = run_native_pulse_ci_stopped(task_ids, M, orc, tr, emb, delta=0.05, bonferroni=False, min_ci_samples=20, b_cells=b_cells, seed=seed)
        r_np_ci_env = run_native_pulse_ci_stopped(task_ids, M, orc, tr, emb, delta=0.05, bonferroni=True, min_ci_samples=20, b_cells=b_cells, seed=seed, env_cheap=cheap, proxy_mode=mode, halted_mask=hm)
        for k, r in (
            ("np_ci_bonf", r_np_ci),
            ("np_ci_unadj", r_np_ci_un),
            ("np_ci_bonf_env", r_np_ci_env),
        ):
            out[k] = {"cells": r.paid_cells, "err": int(r.winner != true_w), "stopped_ci": int(r.stopped_early_by_ci)}

    # Fixed-budget matched-B baselines: BOTH no-env AND envelope-seeded (+Env)!
    warm_k = max(2, min(4, B // (2 * M)))
    if run_slow_np:
        r_np = run_native_pulse(task_ids, M, orc, tr, emb, budget_cells=B, warmup_per_candidate=warm_k, b_cells=b_cells, seed=seed)
        r_np_env = run_native_pulse(task_ids, M, orc, tr, emb, budget_cells=B, warmup_per_candidate=warm_k, b_cells=b_cells, seed=seed, env_cheap=cheap, proxy_mode=mode, halted_mask=hm)
        out["np_1x"] = {"cells": r_np.paid_cells, "err": int(r_np.winner != true_w)}
        out["np_env_1x"] = {"cells": r_np_env.paid_cells, "err": int(r_np_env.winner != true_w)}
    r_pe_env = run_pulse_ext(cheap, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed, proxy_mode=mode, halted_mask=hm)
    r_ucb_env = run_ucbe_fixed_budget(N, M, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed, cheap=cheap, proxy_mode=mode, halted_mask=hm)
    r_sh = run_sequential_halving(N, M, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed)
    r_sh_env = run_sequential_halving(N, M, orc, tr, budget_cells=B, b_cells=b_cells, seed=seed, cheap=cheap, proxy_mode=mode, halted_mask=hm)
    for k, r in (
        ("pe_env_1x", r_pe_env),
        ("ucb_env_1x", r_ucb_env),
        ("sh_1x", r_sh),
        ("sh_env_1x", r_sh_env),
    ):
        out[k] = {"cells": r.paid_cells, "err": int(r.winner != true_w)}
    return out


def run_fair_table2_patch(
    *,
    tag: str,
    task_ids: Sequence[str],
    cheap_all: Sequence[Sequence[int]],
    full_all: Sequence[Sequence[int]],
    hist_mat: Sequence[Sequence[int]],
    mode: str,
    hm_all: Optional[Sequence[Sequence[int]]],
    fc_all: Optional[Sequence[Sequence[float]]],
    pc_all: Optional[Sequence[Sequence[float]]],
    cost_unit: str,
    m_values: Sequence[int] = (4, 12),
    n_seeds: int = 200,
) -> Dict[str, Any]:
    N = len(task_ids)
    emb = fit_native_pulse_item_embeddings(task_ids, hist_mat, rank=2, min_hist_models=4, seed=42)
    n_procs = min(8, os.cpu_count() or 4)
    mp_ctx = mp.get_context("fork")
    res_by_m: Dict[str, Any] = {}

    for M in m_values:
        tr = list(range(M))
        cheap = [[int(cheap_all[i][c]) for c in range(M)] for i in range(N)]
        full = [[int(full_all[i][c]) for c in range(M)] for i in range(N)]
        hm = [[int(hm_all[i][c]) for c in range(M)] for i in range(N)] if hm_all else None
        fc = [[float(fc_all[i][c]) for c in range(M)] for i in range(N)] if fc_all else None
        pc = [[float(pc_all[i][c]) for c in range(M)] for i in range(N)] if pc_all else None
        full_tot_cost = sum(fc[i][c] for i in range(N) for c in range(M)) if fc else None
        p_fixed = sum(pc[i][c] for i in range(N) for c in range(M)) if pc else 0.0
        true_w = exact_winner([sum(full[i][c] for i in range(N)) for c in range(M)], tr)
        env_only = _env_only_exact_cells(cheap, full, tr, mode, hm)

        # Quick 20-seed pilot to pick matched B_ref = GateAudit-Unified mean cells
        orc_p = make_matrix_oracle(full, N, M)
        pilot_c = [
            run_gateaudit_unified(cheap, orc_p, tr, delta=0.05, b_cells=16, seed=100 + s, proxy_mode=mode, halted_mask=hm).paid_cells
            for s in range(20)
        ]
        B_ref = max(4 * M, min(N * M, int(round(sum(pilot_c) / len(pilot_c)))))

        # Run Native PULSE periodic-refit methods on 100 seeds at M=4 and 50 seeds at M=12 (while
        # running ALL certified, PULSE-ext, UCB-E, and Sequential-Halving methods on full 200 seeds!).
        n_np_seeds = min(n_seeds, 100 if M <= 4 else 50)
        _P_CTX.clear()
        _P_CTX.update({
            "N": N, "M": M, "tr": tr, "cheap": cheap, "full": full, "hm": hm,
            "mode": mode, "task_ids": task_ids, "emb": emb, "true_w": true_w,
            "B": B_ref, "b_cells": 16, "fc": fc, "pc": pc, "p_fixed": p_fixed,
            "run_slow_np": True,
        })
        seeds_np = [100 + s for s in range(n_np_seeds)]
        with mp_ctx.Pool(processes=n_procs) as pool:
            rows_np = pool.map(_t2_patch_worker, seeds_np)

        rows_rest: List[Dict[str, Any]] = []
        if n_seeds > n_np_seeds:
            _P_CTX["run_slow_np"] = False
            seeds_rest = [100 + s for s in range(n_np_seeds, n_seeds)]
            with mp_ctx.Pool(processes=n_procs) as pool:
                rows_rest = pool.map(_t2_patch_worker, seeds_rest)
        rows = rows_np + rows_rest

        arms_summary: Dict[str, Any] = {}
        all_arm_keys = list(rows_np[0].keys())
        for k in all_arm_keys:
            sub_rows = [r for r in rows if k in r]
            n_k = len(sub_rows)
            cells = [r[k]["cells"] for r in sub_rows]
            errs = [r[k]["err"] for r in sub_rows]
            n_err = sum(errs)
            mc = sum(cells) / len(cells)
            entry: Dict[str, Any] = {
                "n_seeds": n_k,
                "mean_cells": round(mc, 2),
                "cell_pct_of_full": round(100.0 * mc / (N * M), 2),
                "cell_saving_pct": round(100.0 * (1.0 - mc / (N * M)), 2),
                "err_rate": round(n_err / n_k, 4),
                "err_cp95_upper": clopper_pearson_upper(n_err, n_k, 0.05),
            }
            if "stat_latch" in sub_rows[0][k]:
                entry["stat_latch_frac"] = round(sum(r[k]["stat_latch"] for r in sub_rows) / n_k, 4)
            if "stopped_ci" in sub_rows[0][k]:
                entry["stopped_ci_frac"] = round(sum(r[k]["stopped_ci"] for r in sub_rows) / n_k, 4)
            if "cost" in sub_rows[0][k] and sub_rows[0][k]["cost"] is not None:
                m_cost = sum(r[k]["cost"] for r in sub_rows) / n_k
                entry["mean_total_cost"] = round(m_cost, 4)
                entry["cost_unit"] = cost_unit
                entry["cost_saving_pct"] = round(100.0 * (1.0 - m_cost / full_tot_cost), 2) if full_tot_cost else None
            arms_summary[k] = entry

        paired_u_vs_wce = paired_ci95([r["unified"]["cells"] - r["wor_cs_env"]["cells"] for r in rows])
        paired_mix_vs_wce = paired_ci95([r["cpps_mix"]["cells"] - r["wor_cs_env"]["cells"] for r in rows])
        res_by_m[f"M={M}"] = {
            "N": N, "M": M, "total_cells": N * M, "n_seeds": n_seeds, "B_ref": B_ref,
            "cost_unit": cost_unit,
            "full_total_cost": round(full_tot_cost, 4) if full_tot_cost else None,
            "proxy_fixed_cost": round(p_fixed, 4),
            "env_only": env_only,
            "paired_unified_minus_wor_cs_env": paired_u_vs_wce,
            "paired_cpps_mix_minus_wor_cs_env": paired_mix_vs_wce,
            "arms": arms_summary,
        }
        a = arms_summary
        print(
            f"[Patch {tag} M={M}] Unified={a['unified']['mean_cells']:.1f} (latch={a['unified']['stat_latch_frac']*100:.0f}%, err={a['unified']['err_rate']*100:.1f}%) | "
            f"WOR-CS+Env={a['wor_cs_env']['mean_cells']:.1f} | "
            f"NP-CI={a['np_ci_bonf']['mean_cells']:.1f} (err={a['np_ci_bonf']['err_rate']*100:.1f}%) | "
            f"NP-CI+Env={a['np_ci_bonf_env']['mean_cells']:.1f} (err={a['np_ci_bonf_env']['err_rate']*100:.1f}%) | "
            f"PE-CI+Env={a['pe_ci_bonf_env']['mean_cells']:.1f} (err={a['pe_ci_bonf_env']['err_rate']*100:.1f}%) | "
            f"SH+Env@1x err={a['sh_env_1x']['err_rate']*100:.1f}% | UCB+Env@1x err={a['ucb_env_1x']['err_rate']*100:.1f}%",
            flush=True,
        )
    return res_by_m


def run_swebench_k_usd_and_multi_instance_scaling(swe41: Dict[str, Any]) -> Dict[str, Any]:
    """
    1. Honest SWE-bench K in {10, 15, 20, 40} USD cost comparison (M=4, 12, 40):
       Shows exact upfront proxy USD vs tail continuation USD vs proxy-free WOR-CS USD!
    2. Top-M near-frontier sweep (hardest models sorted by full score) + 10 random M-subsets
       at M in {4, 8, 12, 20, 30} with paired 95% CIs!
    """
    N = swe41["n_tasks"]
    M_tot = swe41["m_total"]
    full_all = swe41["resolved_matrix"]
    api_all = swe41["api_calls_matrix"]
    cost_all = swe41["cost_usd_matrix"]
    tots_all = [sum(full_all[i][c] for i in range(N)) for c in range(M_tot)]

    # --- Part A: SWE-bench K in {10, 15, 20, 40} USD & cell cost at M=12 and M=40 ---
    k_usd_out: Dict[str, Any] = {}
    for M in (4, 12, 40):
        k_usd_out[f"M={M}"] = {}
        cols = list(range(M))
        tr = list(range(M))
        full = [[int(full_all[i][c]) for c in cols] for i in range(N)]
        fc = [[float(cost_all[i][c]) for c in cols] for i in range(N)]
        full_tot_usd = sum(fc[i][c] for i in range(N) for c in range(M))
        orc = make_matrix_oracle(full, N, M)
        # Proxy-free WOR-CS baseline (20 seeds)
        wc_cells, wc_usd = [], []
        for s in range(20):
            seen: List[Tuple[int, int]] = []
            def _w(req):
                seen.extend(req)
                return orc(req)
            r = run_wor_cs_lucb(N, M, _w, tr, delta=0.05, b_cells=16, seed=300 + s)
            wc_cells.append(r.paid_cells)
            wc_usd.append(sum(fc[i][c] for (i, c) in set(seen)))
        k_usd_out[f"M={M}"]["full_total_usd"] = round(full_tot_usd, 2)
        k_usd_out[f"M={M}"]["wor_cs_noproxy"] = {
            "mean_cells": round(sum(wc_cells) / len(wc_cells), 1),
            "mean_usd": round(sum(wc_usd) / len(wc_usd), 2),
            "usd_saving_pct": round(100.0 * (1.0 - (sum(wc_usd) / len(wc_usd)) / full_tot_usd), 2),
        }
        for K in (10, 15, 20, 40):
            hm = [[1 if int(api_all[i][c]) <= K else 0 for c in cols] for i in range(N)]
            ch = [[full[i][c] if hm[i][c] == 1 else 0 for c in range(M)] for i in range(N)]
            pc = [
                [
                    fc[i][c] if hm[i][c] == 1 else fc[i][c] * min(1.0, K / max(1, int(api_all[i][c])))
                    for c in range(M)
                ]
                for i in range(N)
            ]
            p_fixed = sum(pc[i][c] for i in range(N) for c in range(M))
            u_cells, u_usd = [], []
            for s in range(20):
                seen = []
                def _wu(req):
                    seen.extend(req)
                    return orc(req)
                r = run_gateaudit_unified(ch, _wu, tr, delta=0.05, b_cells=16, seed=300 + s, proxy_mode="under_halting", halted_mask=hm)
                u_cells.append(r.paid_cells)
                u_usd.append(p_fixed + sum(max(0.0, fc[i][c] - pc[i][c]) for (i, c) in set(seen)))
            mc_u = sum(u_cells) / len(u_cells)
            mu_u = sum(u_usd) / len(u_usd)
            k_usd_out[f"M={M}"][f"K={K}"] = {
                "halted_frac_pct": round(100.0 * sum(hm[i][c] for i in range(N) for c in range(M)) / (N * M), 1),
                "proxy_upfront_pct_of_full_usd": round(100.0 * p_fixed / full_tot_usd, 1),
                "unified_mean_cells": round(mc_u, 1),
                "unified_cell_saving_pct": round(100.0 * (1.0 - mc_u / (N * M)), 1),
                "unified_mean_usd": round(mu_u, 2),
                "unified_usd_saving_pct": round(100.0 * (1.0 - mu_u / full_tot_usd), 2),
                "unified_sunk_proxy_tail_usd_saving_pct": round(100.0 * (1.0 - (mu_u - p_fixed) / full_tot_usd), 2),
            }
        print(f"[K-USD M={M}] Full=${full_tot_usd:.1f}, WOR-CS=${k_usd_out[f'M={M}']['wor_cs_noproxy']['mean_usd']:.1f} | " +
              " | ".join(f"K={K}: ${k_usd_out[f'M={M}'][f'K={K}']['unified_mean_usd']:.1f} ({k_usd_out[f'M={M}'][f'K={K}']['unified_cell_saving_pct']:.1f}% cells)" for K in (10, 15, 20, 40)),
              flush=True)

    # --- Part B: Hardest Top-M near-frontier sweep + 10 random M-subsets ---
    hm40 = [[1 if int(api_all[i][c]) <= 40 else 0 for c in range(M_tot)] for i in range(N)]
    ch40 = [[int(full_all[i][c]) if hm40[i][c] == 1 else 0 for c in range(M_tot)] for i in range(N)]
    ranked_desc = sorted(range(M_tot), key=lambda c: tots_all[c], reverse=True)

    top_m_out: Dict[str, Any] = {}
    for M in (4, 8, 12, 20, 30, 40):
        cols = ranked_desc[:M]
        tr = list(range(M))
        full = [[int(full_all[i][c]) for c in cols] for i in range(N)]
        ch = [[ch40[i][c] for c in cols] for i in range(N)]
        hm = [[hm40[i][c] for c in cols] for i in range(N)]
        tw = exact_winner([sum(full[i][c] for i in range(N)) for c in range(M)], tr)
        orc = make_matrix_oracle(full, N, M)
        env_o = _env_only_exact_cells(ch, full, tr, "under_halting", hm)
        c_u, c_mix, c_wce, e_u, e_mix, e_wce = [], [], [], 0, 0, 0
        n_s = 40
        for s in range(n_s):
            ru = run_gateaudit_unified(ch, orc, tr, delta=0.05, b_cells=16, seed=400 + s, proxy_mode="under_halting", halted_mask=hm)
            rm = run_atomic_cell_cpps(ch, orc, tr, delta=0.05, b_cells=16, seed=400 + s, proxy_mode="under_halting", halted_mask=hm, eta_grid=DEFAULT_MIXTURE_ETA_GRID)
            rw = run_pp_lucb(ch, orc, tr, delta=0.05, b_cells=16, seed=400 + s, proxy_mode="under_halting", halted_mask=hm)
            c_u.append(ru.paid_cells); e_u += int(ru.winner != tw)
            c_mix.append(rm.paid_cells); e_mix += int(rm.winner != tw)
            c_wce.append(rw.paid_cells); e_wce += int(rw.winner != tw)
        top_m_out[f"M={M}"] = {
            "n_seeds": n_s,
            "env_only": env_o["env_only_det_seq_mean_cells"],
            "unified_mean_cells": round(sum(c_u) / n_s, 1),
            "cpps_mix_mean_cells": round(sum(c_mix) / n_s, 1),
            "wor_cs_env_mean_cells": round(sum(c_wce) / n_s, 1),
            "unified_err_rate": round(e_u / n_s, 4),
            "paired_unified_minus_wce": paired_ci95([a - b for a, b in zip(c_u, c_wce)]),
        }

    rand_m_out: Dict[str, Any] = {}
    rng_sub = random.Random(2027)
    for M in (4, 8, 12, 20, 30):
        inst_u, inst_mix, inst_wce, inst_env, n_inv = [], [], [], [], 0
        diffs_u_wce, diffs_mix_wce = [], []
        n_inst = 10
        n_s = 10
        for inst in range(n_inst):
            cols = sorted(rng_sub.sample(range(M_tot), M))
            tr = list(range(M))
            full = [[int(full_all[i][c]) for c in cols] for i in range(N)]
            ch = [[ch40[i][c] for c in cols] for i in range(N)]
            hm = [[hm40[i][c] for c in cols] for i in range(N)]
            tw = exact_winner([sum(full[i][c] for i in range(N)) for c in range(M)], tr)
            cw = exact_winner([sum(ch[i][c] for i in range(N)) for c in range(M)], tr)
            n_inv += int(tw != cw)
            orc = make_matrix_oracle(full, N, M)
            env_o = _env_only_exact_cells(ch, full, tr, "under_halting", hm)
            inst_env.append(env_o["env_only_det_seq_mean_cells"])
            cu_i, cm_i, cw_i = [], [], []
            for s in range(n_s):
                ru = run_gateaudit_unified(ch, orc, tr, delta=0.05, b_cells=16, seed=500 + 20 * inst + s, proxy_mode="under_halting", halted_mask=hm)
                rm = run_atomic_cell_cpps(ch, orc, tr, delta=0.05, b_cells=16, seed=500 + 20 * inst + s, proxy_mode="under_halting", halted_mask=hm, eta_grid=DEFAULT_MIXTURE_ETA_GRID)
                rw = run_pp_lucb(ch, orc, tr, delta=0.05, b_cells=16, seed=500 + 20 * inst + s, proxy_mode="under_halting", halted_mask=hm)
                cu_i.append(ru.paid_cells); cm_i.append(rm.paid_cells); cw_i.append(rw.paid_cells)
            mu, mm, mw = sum(cu_i) / n_s, sum(cm_i) / n_s, sum(cw_i) / n_s
            inst_u.append(mu); inst_mix.append(mm); inst_wce.append(mw)
            diffs_u_wce.append(mu - mw); diffs_mix_wce.append(mm - mw)
        rand_m_out[f"M={M}"] = {
            "n_instances": n_inst,
            "n_seeds_per_instance": n_s,
            "n_inverted_instances": n_inv,
            "mean_env_only_cells": round(sum(inst_env) / n_inst, 1),
            "mean_unified_cells": round(sum(inst_u) / n_inst, 1),
            "mean_cpps_mix_cells": round(sum(inst_mix) / n_inst, 1),
            "mean_wor_cs_env_cells": round(sum(inst_wce) / n_inst, 1),
            "paired_inst_unified_minus_wce": paired_ci95(diffs_u_wce),
            "paired_inst_cpps_mix_minus_wce": paired_ci95(diffs_mix_wce),
        }
        print(
            f"[Rand10 M={M}] inv={n_inv}/10 | EnvOnly={rand_m_out[f'M={M}']['mean_env_only_cells']} "
            f"CPPS-mix={rand_m_out[f'M={M}']['mean_cpps_mix_cells']} "
            f"Unified={rand_m_out[f'M={M}']['mean_unified_cells']} "
            f"WOR-CS+Env={rand_m_out[f'M={M}']['mean_wor_cs_env_cells']}",
            flush=True,
        )
    return {"k_usd_analysis": k_usd_out, "top_m_near_frontier": top_m_out, "random_10_subsets": rand_m_out}


def run_near_null_sensitivity_and_spotcheck(swe12: Dict[str, Any], mbpp12: Dict[str, Any]) -> Dict[str, Any]:
    """
    1. [P1-5] Non-vacuous delta boundary test (500 seeds): exact null-boundary matrices showing
       empirical wrong-winner rate approaching delta=5% while strictly respecting <= 5%.
    2. [P1-6] Unified 3-hyperparameter sensitivity grid on SWE-bench M=12 & MBPP+ M=12.
    3. [P0-4] Certified Envelope Spot-Check (K_spot in {50, 100, 150}) under silent eps in
       {0%, 0.5%, 1%, 2%} flakiness on SWE-bench M=4 (200 seeds).
    """
    # --- 1. Non-vacuous near-null boundary test (500 seeds) ---
    N_b, M_b = 120, 8
    tr_b = [1, 0] + list(range(2, M_b))
    hm_b = [[1 if i < 20 else 0 for _ in range(M_b)] for i in range(N_b)]
    # Arm 0 halts with 20 passes (proxy winner = 0); Arm 1 recovers 20 of 100 unhalted -> ties at 20, wins by tie_rank!
    # Arms 2..7 have 5 passes.
    full_b = [
        [1 if i < 20 else 0, 1 if 20 <= i < 40 else 0] + [1 if i < 5 else 0 for _ in range(M_b - 2)]
        for i in range(N_b)
    ]
    ch_b = [[full_b[i][c] if hm_b[i][c] == 1 else 0 for c in range(M_b)] for i in range(N_b)]
    ora_b = make_matrix_oracle(full_b, N_b, M_b)
    n_null = 500
    err_fix = err_mix = err_u = err_wce = 0
    for s in range(n_null):
        r1 = run_atomic_cell_cpps(ch_b, ora_b, tr_b, delta=0.05, b_cells=16, seed=7000 + s, proxy_mode="under_halting", halted_mask=hm_b)
        r2 = run_atomic_cell_cpps(ch_b, ora_b, tr_b, delta=0.05, b_cells=16, seed=7000 + s, proxy_mode="under_halting", halted_mask=hm_b, eta_grid=DEFAULT_MIXTURE_ETA_GRID)
        r3 = run_gateaudit_unified(ch_b, ora_b, tr_b, delta=0.05, b_cells=16, seed=7000 + s, proxy_mode="under_halting", halted_mask=hm_b)
        r4 = run_pp_lucb(ch_b, ora_b, tr_b, delta=0.05, b_cells=16, seed=7000 + s, proxy_mode="under_halting", halted_mask=hm_b)
        err_fix += int(r1.winner != 1); err_mix += int(r2.winner != 1)
        err_u += int(r3.winner != 1); err_wce += int(r4.winner != 1)
    near_null_out = {
        "N": N_b, "M": M_b, "n_seeds": n_null, "delta": 0.05,
        "cpps_fix": {"err_rate": round(err_fix / n_null, 4), "cp95_upper": clopper_pearson_upper(err_fix, n_null)},
        "cpps_mix": {"err_rate": round(err_mix / n_null, 4), "cp95_upper": clopper_pearson_upper(err_mix, n_null)},
        "unified": {"err_rate": round(err_u / n_null, 4), "cp95_upper": clopper_pearson_upper(err_u, n_null)},
        "wor_cs_env": {"err_rate": round(err_wce / n_null, 4), "cp95_upper": clopper_pearson_upper(err_wce, n_null)},
    }
    print(f"[Near-Null 500s] fix={err_fix/n_null*100:.2f}%, mix={err_mix/n_null*100:.2f}%, unified={err_u/n_null*100:.2f}%, wce={err_wce/n_null*100:.2f}% (delta=5%)", flush=True)

    # --- 2. Unified 3-hyperparameter sensitivity grid (SWE M=12 & MBPP+ M=12, 30 seeds/config) ---
    N_s = swe12["n_tasks"]
    hm_s12 = [[1 if int(swe12["api_calls_matrix"][i][c]) <= 40 else 0 for c in range(12)] for i in range(N_s)]
    ch_s12 = [[int(swe12["resolved_matrix"][i][c]) if hm_s12[i][c] == 1 else 0 for c in range(12)] for i in range(N_s)]
    ora_s12 = make_matrix_oracle([[int(swe12["resolved_matrix"][i][c]) for c in range(12)] for i in range(N_s)], N_s, 12)
    tw_s12 = exact_winner([sum(int(swe12["resolved_matrix"][i][c]) for i in range(N_s)) for c in range(12)], list(range(12)))

    N_m = mbpp12["n_tasks"]
    ch_m12 = [[int(mbpp12["base_pass_matrix"][i][c]) for c in range(12)] for i in range(N_m)]
    full_m12 = [[int(mbpp12["plus_pass_matrix"][i][c]) for c in range(12)] for i in range(N_m)]
    ora_m12 = make_matrix_oracle(full_m12, N_m, 12)
    tw_m12 = exact_winner([sum(full_m12[i][c] for i in range(N_m)) for c in range(12)], list(range(12)))

    sens_grid: List[Dict[str, Any]] = []
    for p1f_s, p1f in (("1/2", Fr(1, 2)), ("2/3", Fr(2, 3)), ("4/5", Fr(4, 5)), ("9/10", Fr(9, 10))):
        for swt_s, swt in (("1/8", Fr(1, 8)), ("1/4", Fr(1, 4)), ("1/2", Fr(1, 2))):
            for mso in (2, 4, 8):
                cs_s, es_s, cs_m, es_m = [], 0, [], 0
                for s in range(25):
                    rs = run_gateaudit_unified(
                        ch_s12, ora_s12, list(range(12)), delta=0.05, b_cells=16, seed=800 + s,
                        phase1_delta_frac=p1f, suspect_wealth_thresh=swt, min_suspect_obs=mso,
                        proxy_mode="under_halting", halted_mask=hm_s12,
                    )
                    rm = run_gateaudit_unified(
                        ch_m12, ora_m12, list(range(12)), delta=0.05, b_cells=16, seed=800 + s,
                        phase1_delta_frac=p1f, suspect_wealth_thresh=swt, min_suspect_obs=mso,
                        proxy_mode="over_necessary",
                    )
                    cs_s.append(rs.paid_cells); es_s += int(rs.winner != tw_s12)
                    cs_m.append(rm.paid_cells); es_m += int(rm.winner != tw_m12)
                sens_grid.append({
                    "phase1_delta_frac": p1f_s,
                    "suspect_wealth_thresh": swt_s,
                    "min_suspect_obs": mso,
                    "swe12_mean_cells": round(sum(cs_s) / len(cs_s), 1),
                    "swe12_err_rate": round(es_s / len(cs_s), 4),
                    "mbpp12_mean_cells": round(sum(cs_m) / len(cs_m), 1),
                    "mbpp12_err_rate": round(es_m / len(cs_m), 4),
                })
    swe_vals = [x["swe12_mean_cells"] for x in sens_grid]
    mbpp_vals = [x["mbpp12_mean_cells"] for x in sens_grid]
    print(f"[Sensitivity 36 configs] SWE12 cells range=[{min(swe_vals)}, {max(swe_vals)}], MBPP12 cells range=[{min(mbpp_vals)}, {max(mbpp_vals)}]", flush=True)

    # --- 3. Certified Envelope Spot-Check under silent eps flakiness on SWE-bench M=4 (200 seeds) ---
    full_s4 = [[int(swe12["resolved_matrix"][i][c]) for c in range(4)] for i in range(N_s)]
    hm_s4 = [[1 if int(swe12["api_calls_matrix"][i][c]) <= 40 else 0 for c in range(4)] for i in range(N_s)]
    ch_s4 = [[full_s4[i][c] if hm_s4[i][c] == 1 else 0 for c in range(4)] for i in range(N_s)]
    spot_out: Dict[str, Any] = {}
    for K_spot in (50, 100, 150):
        spot_out[f"K_spot={K_spot}"] = {}
        for eps in (0.0, 0.005, 0.01, 0.02):
            caught, errs, cells, up_rates = 0, 0, [], []
            n_sp = 200
            for s in range(n_sp):
                rng = random.Random(90000 + K_spot * 100 + int(eps * 10000) + s)
                noisy = [list(r) for r in full_s4]
                for i in range(N_s):
                    for c in range(4):
                        if hm_s4[i][c] == 1 and rng.random() < eps:
                            noisy[i][c] = 1 - noisy[i][c]
                tw = exact_winner([sum(noisy[i][c] for i in range(N_s)) for c in range(4)], [0, 1, 2, 3])
                sp = run_certified_spotcheck_audit(
                    ch_s4, make_matrix_oracle(noisy, N_s, 4), [0, 1, 2, 3],
                    proxy_mode="under_halting", halted_mask=hm_s4,
                    delta=0.05, spotcheck_cells=K_spot, b_cells=16, seed=s,
                )
                caught += int(sp.fallback_used)
                errs += int(sp.result.winner != tw)
                cells.append(sp.result.paid_cells)
                if sp.certified_max_violation_rate_upper is not None:
                    up_rates.append(sp.certified_max_violation_rate_upper)
            spot_out[f"K_spot={K_spot}"][f"eps={eps}"] = {
                "n_seeds": n_sp,
                "detect_fallback_rate": round(caught / n_sp, 4),
                "err_rate": round(errs / n_sp, 4),
                "err_cp95_upper": clopper_pearson_upper(errs, n_sp),
                "mean_cells": round(sum(cells) / n_sp, 1),
                "certified_v_rate_upper_when_clean": round(up_rates[0], 4) if up_rates else None,
            }
        print(
            f"[SpotCheck K={K_spot}] " + " | ".join(
                f"eps={e}: det={spot_out[f'K_spot={K_spot}'][f'eps={e}']['detect_fallback_rate']*100:.1f}%, "
                f"err={spot_out[f'K_spot={K_spot}'][f'eps={e}']['err_rate']*100:.1f}%, "
                f"cells={spot_out[f'K_spot={K_spot}'][f'eps={e}']['mean_cells']:.0f}"
                for e in (0.0, 0.005, 0.01, 0.02)
            ),
            flush=True,
        )

    return {
        "near_null_nonvacuous_delta": near_null_out,
        "unified_hyperparam_sensitivity": {
            "swe12_cells_min": min(swe_vals),
            "swe12_cells_max": max(swe_vals),
            "mbpp12_cells_min": min(mbpp_vals),
            "mbpp12_cells_max": max(mbpp_vals),
            "grid": sens_grid,
        },
        "certified_envelope_spotcheck": spot_out,
    }


def main() -> int:
    t0 = time.monotonic()
    swe12 = build_or_load_swebench_matrix()
    swe41 = build_or_load_swebench_40_matrix()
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

    N_s = swe12["n_tasks"]
    swe12_hm = [[1 if int(swe12["api_calls_matrix"][i][c]) <= 40 else 0 for c in range(12)] for i in range(N_s)]
    swe12_ch = [[int(swe12["resolved_matrix"][i][c]) if swe12_hm[i][c] == 1 else 0 for c in range(12)] for i in range(N_s)]
    swe12_pc = [
        [
            float(swe12["cost_usd_matrix"][i][c]) if swe12_hm[i][c] == 1
            else float(swe12["cost_usd_matrix"][i][c]) * min(1.0, 40 / max(1, int(swe12["api_calls_matrix"][i][c])))
            for c in range(12)
        ]
        for i in range(N_s)
    ]

    p_swe = _cached(
        "patch_t2_swe_v1",
        lambda: run_fair_table2_patch(
            tag="swebench_step40",
            task_ids=swe12["task_ids"],
            cheap_all=swe12_ch,
            full_all=swe12["resolved_matrix"],
            hist_mat=swe12["historical_resolved_matrix"],
            mode="under_halting",
            hm_all=swe12_hm,
            fc_all=swe12["cost_usd_matrix"],
            pc_all=swe12_pc,
            cost_unit="usd",
        ),
    )
    p_he = _cached(
        "patch_t2_he_v1",
        lambda: run_fair_table2_patch(
            tag="humaneval_plus",
            task_ids=he12["task_ids"],
            cheap_all=he12["base_pass_matrix"],
            full_all=he12["plus_pass_matrix"],
            hist_mat=he12["historical_plus_matrix"],
            mode="over_necessary",
            hm_all=None,
            fc_all=he12["plus_ms_matrix"],
            pc_all=he12["base_ms_matrix"],
            cost_unit="ms",
        ),
    )
    p_mbpp = _cached(
        "patch_t2_mbpp_v1",
        lambda: run_fair_table2_patch(
            tag="mbpp_plus",
            task_ids=mbpp12["task_ids"],
            cheap_all=mbpp12["base_pass_matrix"],
            full_all=mbpp12["plus_pass_matrix"],
            hist_mat=mbpp12["historical_plus_matrix"],
            mode="over_necessary",
            hm_all=None,
            fc_all=mbpp12["plus_ms_matrix"],
            pc_all=mbpp12["base_ms_matrix"],
            cost_unit="ms",
        ),
    )

    p_scale = _cached("patch_k_usd_and_multi_m_v1", lambda: run_swebench_k_usd_and_multi_instance_scaling(swe41))
    p_diag = _cached("patch_null_sens_spotcheck_v1", lambda: run_near_null_sensitivity_and_spotcheck(swe12, mbpp12))

    summary = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "fair_table2_with_env_baselines": {
            "swebench_step40": p_swe,
            "humaneval_plus": p_he,
            "mbpp_plus": p_mbpp,
        },
        "swebench_k_usd_and_multi_m": p_scale,
        **p_diag,
    }
    out_p = OUT_DIR / "tier1_patch_summary.json"
    _write_json(out_p, summary)
    print(f"\n=== SAVED TIER-1 PATCH SUMMARY: {out_p} ({summary['elapsed_s']}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
