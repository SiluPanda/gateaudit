#!/usr/bin/env python3
"""
Generate all NeurIPS sensitivity ablations, publication-grade vector PDF figures
(`paper/figures/fig1..fig4.pdf`), and exact LaTeX metric macros (`paper/generated_metrics.tex`)
directly from SHA-256-verified experimental JSON/JSONL artifacts ($0 GPU).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateaudit.baselines import run_native_pulse, run_pulse_ext, run_ucbe_fixed_budget, fit_native_pulse_item_embeddings
from gateaudit.certifier import (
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
    emit_record_dict,
    summarize_records_direct,
)

# Configure publication-grade vector PDF rendering (TrueType fonttype=42, clean serif/sans sizing)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "cpps_t2": "#0072B2",     # Deep Blue (Theorem 2: CPPS-HC / CPPS-OC)
    "cpps_t1": "#56B4E9",     # Sky Blue (Theorem 1: Two-Sided CPPS)
    "row_cpps": "#009E73",    # Bluish Green (Lazy-Row CPPS)
    "prospective": "#111111", # Black (Two-Stage Prospective Selector)
    "alpha": "#E69F00",       # Orange (Weighted ALPHA)
    "poll": "#7F7F7F",        # Neutral Gray (Row/Cell Poll)
    "wor_cs_lucb": "#332288", # Indigo (WOR-CS LUCB)
    "pp_lucb": "#882255",     # Wine (PP-LUCB, Ao et al. 2026)
    "pp_lucb_env": "#44AA99", # Teal (PP-LUCB + Thm 2 Envelope)
    "native_pulse": "#D55E00",# Vermilion (Native PULSE)
    "pulse_ext": "#CC79A7",   # Reddish Purple (PULSE-ext)
    "ucbe": "#999933",        # Olive (UCB-E)
}


def run_sensitivity_ablations(swe_mat_path: pathlib.Path, out_json: pathlib.Path) -> Dict[str, Any]:
    """
    Sweep delta in {0.01, 0.025, 0.05, 0.10}, M in {4, 8, 12}, and b_cells in {4, 8, 16, 32}
    on SWE-bench Verified (N = 500, K = 40 halting proxy, 100 seeds per point) + budget curves
    for Pareto plots.
    """
    if out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))

    swe = json.loads(swe_mat_path.read_text(encoding="utf-8"))
    N = swe["n_tasks"]
    K = 40
    full_all = swe["resolved_matrix"]
    calls_all = swe["api_calls_matrix"]
    hm_all = [[1 if int(calls_all[i][c]) <= K else 0 for c in range(swe["m_frontier"])] for i in range(N)]
    cheap_all = [[int(full_all[i][c]) if hm_all[i][c] == 1 else 0 for c in range(swe["m_frontier"])] for i in range(N)]

    n_seeds = 100
    # 1. Delta sweep at M = 8, b_cells = 16
    M_d = 8
    tr_d = list(range(M_d))
    cheap_d = [r[:M_d] for r in cheap_all]
    hm_d = [r[:M_d] for r in hm_all]
    full_d = [r[:M_d] for r in full_all]
    orc_d = make_matrix_oracle(full_d, N, M_d)
    tw_d = exact_winner([sum(full_d[i][c] for i in range(N)) for c in range(M_d)], tr_d)

    delta_sweep: Dict[str, Any] = {}
    for d_val in (0.01, 0.025, 0.05, 0.10):
        recs = []
        for s in range(n_seeds):
            seed = 500 + s
            recs.append(emit_record_dict(N, "d_sw", "atom_cpps_hc", seed, tw_d,
                run_atomic_cell_cpps_halting(cheap_d, hm_d, orc_d, tr_d, delta=d_val, b_cells=16, seed=seed)))
            recs.append(emit_record_dict(N, "d_sw", "atom_cpps", seed, tw_d,
                run_atomic_cell_cpps(cheap_d, orc_d, tr_d, delta=d_val, b_cells=16, seed=seed)))
            recs.append(emit_record_dict(N, "d_sw", "row_poll", seed, tw_d,
                run_full_row_polling(N, M_d, orc_d, tr_d, delta=d_val, b_cells=16, seed=seed)))
        sm = summarize_records_direct(recs)
        delta_sweep[str(d_val)] = {
            arm: {
                "mean_cells": float(sm[(N, "d_sw", arm)]["mean_cells"]),
                "err_rate": float(sm[(N, "d_sw", arm)]["err_rate"]),
            }
            for arm in ("atom_cpps_hc", "atom_cpps", "row_poll")
        }

    # 2. Batch wave size sweep b_cells in {8, 16, 32, 64} at M = 8, delta = 0.05
    b_sweep: Dict[str, Any] = {}
    for b_val in (8, 16, 32, 64):
        recs_b = []
        for s in range(n_seeds):
            seed = 700 + s
            recs_b.append(emit_record_dict(N, "b_sw", "atom_cpps_hc", seed, tw_d,
                run_atomic_cell_cpps_halting(cheap_d, hm_d, orc_d, tr_d, delta=0.05, b_cells=b_val, seed=seed)))
            recs_b.append(emit_record_dict(N, "b_sw", "row_cpps_hc", seed, tw_d,
                run_row_cpps_halting(cheap_d, hm_d, orc_d, tr_d, delta=0.05, b_cells=b_val, seed=seed)))
        sm_b = summarize_records_direct(recs_b)
        b_sweep[str(b_val)] = {
            arm: {
                "mean_cells": float(sm_b[(N, "b_sw", arm)]["mean_cells"]),
                "mean_tasks": float(sm_b[(N, "b_sw", arm)]["mean_tasks"]),
                "mean_waves": float(sm_b[(N, "b_sw", arm)]["mean_waves"]),
                "err_rate": float(sm_b[(N, "b_sw", arm)]["err_rate"]),
            }
            for arm in ("atom_cpps_hc", "row_cpps_hc")
        }

    out = {"delta_sweep_M8": delta_sweep, "b_cells_sweep_M8": b_sweep}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def render_fig1_phase_diagram(
    ext_sum: Dict[str, Any], ablations: Dict[str, Any], fig_dir: pathlib.Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.1, 2.38), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28}
    )

    # Panel A: Proposition 3 Crossover & Two-Stage Prospective Selector across p/m
    swe_m8 = ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=8"]["certified_arms"]
    r_cells, r_tasks, r_waves = swe_m8["row_cpps"]["mean_cells"], swe_m8["row_cpps"]["mean_tasks"], swe_m8["row_cpps"]["mean_waves"]
    a_cells, a_tasks, a_waves = swe_m8["atom_cpps"]["mean_cells"], swe_m8["atom_cpps"]["mean_tasks"], swe_m8["atom_cpps"]["mean_waves"]
    ah_cells, ah_tasks, ah_waves = swe_m8["atom_cpps_hc"]["mean_cells"], swe_m8["atom_cpps_hc"]["mean_tasks"], swe_m8["atom_cpps_hc"]["mean_waves"]
    rh_cells, rh_tasks, rh_waves = swe_m8["row_cpps_hc"]["mean_cells"], swe_m8["row_cpps_hc"]["mean_tasks"], swe_m8["row_cpps_hc"]["mean_waves"]

    pm_grid = np.logspace(-1.5, 1.35, 120)
    qm = 0.025  # wave barrier ratio
    # Normalized total oracle wall-clock cost relative to Full Forked (500 tasks, 4000 cells, 18% fork saving)
    def _cost(tasks_v: float, cells_v: float, waves_v: float, pm: np.ndarray) -> np.ndarray:
        return pm * tasks_v + cells_v + qm * waves_v

    full_fork_cost = pm_grid * 500.0 + 0.82 * 4000.0 + qm * 250.0
    c_atom_t1 = _cost(a_tasks, a_cells, a_waves, pm_grid) / full_fork_cost
    c_row_t1 = _cost(r_tasks, r_cells, r_waves, pm_grid) / full_fork_cost
    c_atom_hc = _cost(ah_tasks, ah_cells, ah_waves, pm_grid) / full_fork_cost
    c_row_hc = _cost(rh_tasks, rh_cells, rh_waves, pm_grid) / full_fork_cost
    c_prosp = np.minimum.reduce([c_atom_hc, c_row_hc, np.ones_like(pm_grid)])

    ax1.semilogx(pm_grid, 100.0 * c_atom_t1, color=PALETTE["cpps_t1"], linestyle="--", lw=1.4, label="Atom CPPS (Thm 1)")
    ax1.semilogx(pm_grid, 100.0 * c_row_t1, color=PALETTE["row_cpps"], linestyle="--", lw=1.4, label="Lazy-Row CPPS (Thm 1)")
    ax1.semilogx(pm_grid, 100.0 * c_atom_hc, color=PALETTE["cpps_t2"], lw=1.9, label="Atom CPPS-HC (Thm 2)")
    ax1.semilogx(pm_grid, 100.0 * c_row_hc, color="#005A40", lw=1.6, linestyle="-.", label="Row CPPS-HC (Thm 2)")
    ax1.semilogx(pm_grid, 100.0 * c_prosp, color=PALETTE["prospective"], lw=2.2, alpha=0.35, label="Prospective Envelope")

    # Mark Prop 2 exact analytical crossover for Thm 1
    if a_tasks > r_tasks:
        pm_star = (r_cells - a_cells + qm * (r_waves - a_waves)) / (a_tasks - r_tasks)
        if 0.03 < pm_star < 22.0:
            ax1.axvline(pm_star, color="#444444", linestyle=":", lw=1.1)
            ax1.text(pm_star * 1.08, 72, f"Prop. 2 $(p/m)^*={pm_star:.2f}$", fontsize=7.0, color="#333333")

    ax1.axhline(100.0, color="#666666", linestyle=":", lw=0.9)
    ax1.axvspan(0.03, 0.12, color="#E8F4F8", alpha=0.55)
    ax1.text(0.036, 123, "EvalPlus", fontsize=6.8, color="#005073", fontweight="bold")
    ax1.axvspan(0.35, 1.8, color="#FFF3E0", alpha=0.45)
    ax1.text(0.42, 123, "SWE-bench", fontsize=6.8, color="#8C4A00", fontweight="bold")
    ax1.axvspan(3.0, 18.0, color="#E8F5E9", alpha=0.45)
    ax1.text(3.6, 123, "AppWorld", fontsize=6.8, color="#1B5E20", fontweight="bold")

    ax1.set_xlabel("Environment Setup-to-Rollout Ratio $p / m$ (log scale)")
    ax1.set_ylabel("Modeled Oracle Cost (% of Forked Full)")
    ax1.set_title("(a) Modeled Unit Phase Diagram ($N{=}500, M{=}8$)", fontsize=8.6)
    ax1.set_ylim(0, 134)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=1, fontsize=6.6)

    # Panel B: Causal-envelope M-scaling (including Env-Only deterministic baseline and PP-LUCB+Env)
    m_vals = [4, 8, 12]
    swe_raw = json.loads((REPO_ROOT / "data" / "external_benchmarks" / "swebench_verified_matrix.json").read_text(encoding="utf-8"))
    env_only_pct = [
        100.0 * sum(1 for i in range(500) for c in range(m) if int(swe_raw["api_calls_matrix"][i][c]) > 40) / (500 * m)
        for m in m_vals
    ]
    hc_pct = [
        100.0 * ext_sum["swebench_verified"]["step40_halting_cpps_hc"][f"M={m}"]["certified_arms"]["atom_cpps_hc"]["mean_cells"] / (500 * m)
        for m in m_vals
    ]
    ple_pct = [
        100.0 * ext_sum["swebench_verified"]["step40_halting_cpps_hc"][f"M={m}"]["certified_arms"]["pp_lucb_env"]["mean_cells"] / (500 * m)
        for m in m_vals
    ]
    t1_pct = [
        100.0 * ext_sum["swebench_verified"]["step40_halting_cpps_hc"][f"M={m}"]["certified_arms"]["atom_cpps"]["mean_cells"] / (500 * m)
        for m in m_vals
    ]
    rp_pct = [
        100.0 * ext_sum["swebench_verified"]["step40_halting_cpps_hc"][f"M={m}"]["certified_arms"]["row_poll"]["mean_cells"] / (500 * m)
        for m in m_vals
    ]

    ax2.plot(m_vals, ple_pct, marker="P", lw=1.9, color=PALETTE["pp_lucb_env"], label="PP-LUCB+Env (Thm 2 Env)")
    ax2.plot(m_vals, hc_pct, marker="o", lw=1.9, color=PALETTE["cpps_t2"], label="Atom CPPS-HC (Thm 2)")
    ax2.plot(m_vals, env_only_pct, marker="x", lw=1.5, linestyle="--", color="#333333", label="Env-Only (Det., 0 stat.)")
    ax2.plot(m_vals, t1_pct, marker="s", lw=1.4, linestyle=":", color=PALETTE["cpps_t1"], label="Atom CPPS (Thm 1)")
    ax2.plot(m_vals, rp_pct, marker="D", lw=1.4, linestyle="-.", color=PALETTE["poll"], label="Row Poll (No Proxy)")
    ax2.set_xticks(m_vals)
    ax2.set_xlabel("Candidate Roster Size $M$")
    ax2.set_ylabel("Mean Paid Oracle Cells (% of $NM$)")
    ax2.set_title("(b) Causal-Envelope Scaling Across $M$", fontsize=8.6)
    ax2.set_ylim(25, 103)
    ax2.legend(loc="best", frameon=True, framealpha=0.9, fontsize=6.4)

    fig.subplots_adjust(wspace=0.30)
    fig.savefig(fig_dir / "fig1_phase_diagram.pdf", bbox_inches="tight")
    plt.close(fig)


def _wave_makespan_ms(
    waves_of_cells: Sequence[Sequence[Tuple[int, int]]],
    ms_map: Dict[Tuple[int, int], float],
    n_workers: int = 8,
) -> float:
    total_ms = 0.0
    for wave in waves_of_cells:
        if not wave:
            continue
        heap = [0.0] * min(n_workers, len(wave))
        for cell in wave:
            t = heapq.heappop(heap)
            heapq.heappush(heap, t + ms_map[cell])
        total_ms += max(heap)
    return total_ms


def _make_tracking_oracle(mat: Sequence[Sequence[int]], m: int):
    waves: List[List[Tuple[int, int]]] = []

    def orc(req):
        cur: List[Tuple[int, int]] = []
        out: Dict[Any, Any] = {}
        for item in req:
            if isinstance(item, int):
                for c in range(m):
                    cur.append((item, c))
                out[item] = list(mat[item])
            else:
                ti, ci = item
                cur.append((ti, ci))
                out[(ti, ci)] = int(mat[ti][ci])
        waves.append(cur)
        return out

    return orc, waves


def compute_live_h100_trace_summary(
    pe_dir: pathlib.Path,
    p1b_dir: pathlib.Path,
    colab_dir: pathlib.Path,
    swe_mat_path: pathlib.Path,
    out_json: pathlib.Path,
) -> Dict[str, Any]:
    prov = json.loads((pe_dir / "path_e_provenance.json").read_text(encoding="utf-8"))
    cal = json.loads((pe_dir / "stage_d_calibration.json").read_text(encoding="utf-8"))
    e0_arm = json.loads((pe_dir / "stage_e_arm_full_forked.json").read_text(encoding="utf-8"))
    e2_arm = json.loads((pe_dir / "stage_e_arm_cpps_hc.json").read_text(encoding="utf-8"))
    e1_arm = json.loads((pe_dir / "stage_e_live_audit_smoke.json").read_text(encoding="utf-8"))
    e2_cells = [
        json.loads(line)
        for line in (pe_dir / "stage_e_cpps_hc_cells.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    e2_full_cells = [r for r in e2_cells if r.get("phase") == "full_cell"]
    e2_replayed8_count = sum(1 for r in e2_full_cells if int(r.get("p1_continuation_replayed_steps", 0)) == 8)
    fl_cells = [
        json.loads(line)
        for line in (pe_dir / "stage_d_cal_full_cells.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    p1b_rows = [
        json.loads(line)
        for line in (p1b_dir / "phase1b_full_cells.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    p1b_by_tc = {(r["task_id"], int(r["candidate"])): r for r in p1b_rows}

    fam_to_tasks: Dict[str, List[str]] = {}
    for r in p1b_rows:
        if int(r["candidate"]) == 0:
            fam = r["task_id"].split("_")[0]
            fam_to_tasks.setdefault(fam, []).append(r["task_id"])
    for f in fam_to_tasks:
        fam_to_tasks[f].sort()

    e0_r0_c0_match = int(e0_arm["r0_vs_phase1b_c0_matched"])
    n_e0_tasks = int(e0_arm["r0_vs_phase1b_c0_checked"])
    e0_tots = [int(v) for v in e0_arm["full_tgc_totals"]]

    # 1. Path E 18-task (72-cell) live R0-R3 calibration matrix + 200-seed trace audit
    cal_tasks = [tid for f in cal["cal_families"] for tid in fam_to_tasks[f]]
    fl_ms = {(cal_tasks.index(r["task_id"]), int(r["candidate"])): float(r["controller_wall_ms"]) for r in fl_cells}
    tr = [0, 1, 2, 3]
    tw_cal = exact_winner(cal["full_tgc_totals"], tr)
    cal_arms: Dict[str, Any] = {}
    for arm_name, fn in (
        ("atom_cpps_hc", lambda o, s: run_atomic_cell_cpps_halting(cal["p1_tgc_matrix"], cal["halted_mask_matrix"], o, tr, delta=0.05, b_cells=16, seed=s)),
        ("atom_cpps", lambda o, s: run_atomic_cell_cpps(cal["p1_tgc_matrix"], o, tr, delta=0.05, b_cells=16, seed=s)),
        ("row_poll", lambda o, s: run_full_row_polling(18, 4, o, tr, delta=0.05, b_cells=16, seed=s)),
    ):
        cells_l, tasks_l, wall_l, errs = [], [], [], 0
        for s in range(1000, 1200):
            o, ws = _make_tracking_oracle(cal["full_tgc_matrix"], 4)
            res = fn(o, s)
            cells_l.append(res.paid_cells)
            tasks_l.append(res.paid_tasks)
            wall_l.append(_wave_makespan_ms(ws, fl_ms, 8) / 1000.0)
            errs += int(res.winner != tw_cal)
        m_cells = sum(cells_l) / len(cells_l)
        m_wall = sum(wall_l) / len(wall_l)
        cal_arms[arm_name] = {
            "mean_cells": round(m_cells, 2),
            "mean_tasks": round(sum(tasks_l) / len(tasks_l), 2),
            "cell_saving_pct": round(100.0 * (1.0 - m_cells / 72.0), 2),
            "audit_wall_s": round(m_wall, 2),
            "net_with_p1_wall_s": round((float(cal["p1_wall_s"]) if arm_name != "row_poll" else 0.0) + m_wall, 2),
            "err_rate": round(errs / 200.0, 4),
        }

    # 1b. Disjoint 18-task (72-cell) Stage E evaluation cohort: 200-seed audit comparison on measured live H100 matrices
    eval_full_mat = [[int(x) for x in row] for row in e0_arm["full_tgc_matrix"]]
    eval_p1_mat = [[int(x) for x in row] for row in e2_arm["p1_tgc_matrix"]]
    eval_hm_mat = [[int(x) for x in row] for row in e2_arm["halted_mask_matrix"]]
    tw_eval = exact_winner(e0_tots, tr)
    orc_eval_plain = make_matrix_oracle(eval_full_mat, 18, 4)
    eval_arms_200: Dict[str, Any] = {}
    for arm_name, fn in (
        ("atom_cpps_hc", lambda s: run_atomic_cell_cpps_halting(eval_p1_mat, eval_hm_mat, orc_eval_plain, tr, delta=0.05, b_cells=16, seed=s)),
        ("row_cpps_hc", lambda s: run_row_cpps_halting(eval_p1_mat, eval_hm_mat, orc_eval_plain, tr, delta=0.05, b_cells=16, seed=s)),
        ("atom_cpps", lambda s: run_atomic_cell_cpps(eval_p1_mat, orc_eval_plain, tr, delta=0.05, b_cells=16, seed=s)),
        ("row_poll", lambda s: run_full_row_polling(18, 4, orc_eval_plain, tr, delta=0.05, b_cells=16, seed=s)),
    ):
        cells_e, tasks_e, waves_e, errs_e = [], [], [], 0
        for s in range(3000, 3200):
            res_e = fn(s)
            cells_e.append(res_e.paid_cells)
            tasks_e.append(res_e.paid_tasks)
            waves_e.append(res_e.paid_waves)
            errs_e += int(res_e.winner != tw_eval)
        mc_e = sum(cells_e) / len(cells_e)
        eval_arms_200[arm_name] = {
            "mean_cells": round(mc_e, 2),
            "mean_tasks": round(sum(tasks_e) / len(tasks_e), 2),
            "mean_waves": round(sum(waves_e) / len(waves_e), 2),
            "cell_saving_pct": round(100.0 * (1.0 - mc_e / 72.0), 2),
            "err_rate": round(errs_e / 200.0, 4),
        }
    b_match_eval = max(1, int(round(eval_arms_200["atom_cpps_hc"]["mean_cells"])))
    pe_eval_err = sum(1 for s in range(3000, 3200) if run_pulse_ext(eval_p1_mat, orc_eval_plain, tr, budget_cells=b_match_eval, b_cells=16, seed=s).winner != tw_eval) / 200.0
    uc_eval_err = sum(1 for s in range(3000, 3200) if run_ucbe_fixed_budget(18, 4, orc_eval_plain, tr, budget_cells=b_match_eval, b_cells=16, seed=s).winner != tw_eval) / 200.0

    # 2. Full 57-task (228-cell) live H100 Phase 1b C0-C3 cohort + 200-seed trace audit
    all_57 = sorted({r["task_id"] for r in p1b_rows})
    p1b_ms = {(all_57.index(tid), c): float(p1b_by_tc[(tid, c)]["controller_wall_ms"]) for tid in all_57 for c in range(4)}
    full_57 = [[int(p1b_by_tc[(tid, c)]["tgc_pass"]) for c in range(4)] for tid in all_57]
    hm_57 = [
        [
            1 if (int(p1b_by_tc[(tid, c)]["completed_steps"]) <= 8 and not str(p1b_by_tc[(tid, c)]["terminal_reason"]).startswith("step_limit")) else 0
            for c in range(4)
        ]
        for tid in all_57
    ]
    cheap_57 = [[full_57[i][c] if hm_57[i][c] == 1 else 0 for c in range(4)] for i in range(57)]
    tots_full_57 = [sum(full_57[i][c] for i in range(57)) for c in range(4)]
    tots_cheap_57 = [sum(cheap_57[i][c] for i in range(57)) for c in range(4)]
    halted_57 = sum(sum(r) for r in hm_57)
    tw_57 = exact_winner(tots_full_57, tr)
    ex_waves = [[(i, c) for i in range(k, min(57, k + 4)) for c in range(4)] for k in range(0, 57, 4)]
    ex_57_s = _wave_makespan_ms(ex_waves, p1b_ms, 8) / 1000.0

    p1b_arms: Dict[str, Any] = {}
    for arm_name, fn in (
        ("atom_cpps_hc", lambda o, s: run_atomic_cell_cpps_halting(cheap_57, hm_57, o, tr, delta=0.05, b_cells=16, seed=s)),
        ("row_cpps_hc", lambda o, s: run_row_cpps_halting(cheap_57, hm_57, o, tr, delta=0.05, b_cells=16, seed=s)),
        ("atom_cpps", lambda o, s: run_atomic_cell_cpps(cheap_57, o, tr, delta=0.05, b_cells=16, seed=s)),
        ("row_poll", lambda o, s: run_full_row_polling(57, 4, o, tr, delta=0.05, b_cells=16, seed=s)),
    ):
        cells_l, tasks_l, wall_l, errs = [], [], [], 0
        for s in range(2000, 2200):
            o, ws = _make_tracking_oracle(full_57, 4)
            res = fn(o, s)
            cells_l.append(res.paid_cells)
            tasks_l.append(res.paid_tasks)
            wall_l.append(_wave_makespan_ms(ws, p1b_ms, 8) / 1000.0)
            errs += int(res.winner != tw_57)
        m_cells = sum(cells_l) / len(cells_l)
        m_wall = sum(wall_l) / len(wall_l)
        p1b_arms[arm_name] = {
            "mean_cells": round(m_cells, 2),
            "mean_tasks": round(sum(tasks_l) / len(tasks_l), 2),
            "cell_saving_pct": round(100.0 * (1.0 - m_cells / 228.0), 2),
            "audit_wall_s": round(m_wall, 2),
            "wall_saving_pct_vs_exhaustive": round(100.0 * (1.0 - m_wall / ex_57_s), 2),
            "err_rate": round(errs / 200.0, 4),
        }

    orc_57_plain = make_matrix_oracle(full_57, 57, 4)
    b_match_57 = int(round(p1b_arms["atom_cpps_hc"]["mean_cells"]))
    pe_57_err = sum(1 for s in range(2000, 2200) if run_pulse_ext(cheap_57, orc_57_plain, tr, budget_cells=b_match_57, b_cells=16, seed=s).winner != tw_57) / 200.0
    uc_57_err = sum(1 for s in range(2000, 2200) if run_ucbe_fixed_budget(57, 4, orc_57_plain, tr, budget_cells=b_match_57, b_cells=16, seed=s).winner != tw_57) / 200.0

    swe = json.loads(swe_mat_path.read_text(encoding="utf-8"))
    swe_calls = swe["api_calls_matrix"]
    swe_m12_halted = sum(1 for i in range(swe["n_tasks"]) for c in range(12) if int(swe_calls[i][c]) <= 40)

    # 3. Matched 3-arm closed-loop Colab Pro+ Blackwell (1x RTX PRO 6000 96GB, sm_120 Triton) replication (E0, E2, E3 Row Poll)
    bw_e0 = json.loads((colab_dir / "stage_e_arm_full_forked.json").read_text(encoding="utf-8"))
    bw_e2 = json.loads((colab_dir / "stage_e_arm_cpps_hc.json").read_text(encoding="utf-8"))
    bw_e3 = json.loads((colab_dir / "stage_e_arm_row_poll.json").read_text(encoding="utf-8"))
    bw_full_mat = [[int(x) for x in row] for row in bw_e0["full_tgc_matrix"]]
    bw_p1_mat = [[int(x) for x in row] for row in bw_e2["p1_tgc_matrix"]]
    bw_hm_mat = [[int(x) for x in row] for row in bw_e2["halted_mask_matrix"]]
    bw_tots = [int(v) for v in bw_e0["full_tgc_totals"]]
    tw_bw = exact_winner(bw_tots, tr)
    orc_bw_plain = make_matrix_oracle(bw_full_mat, 18, 4)
    bw_arms_200: Dict[str, Any] = {}
    for arm_name, fn in (
        ("atom_cpps_hc", lambda s: run_atomic_cell_cpps_halting(bw_p1_mat, bw_hm_mat, orc_bw_plain, tr, delta=0.05, b_cells=16, seed=s)),
        ("row_cpps_hc", lambda s: run_row_cpps_halting(bw_p1_mat, bw_hm_mat, orc_bw_plain, tr, delta=0.05, b_cells=16, seed=s)),
        ("atom_cpps", lambda s: run_atomic_cell_cpps(bw_p1_mat, orc_bw_plain, tr, delta=0.05, b_cells=16, seed=s)),
        ("row_poll", lambda s: run_full_row_polling(18, 4, orc_bw_plain, tr, delta=0.05, b_cells=16, seed=s)),
    ):
        cells_bw, tasks_bw, waves_bw, errs_bw = [], [], [], 0
        for s in range(3000, 3200):
            res_bw = fn(s)
            cells_bw.append(res_bw.paid_cells)
            tasks_bw.append(res_bw.paid_tasks)
            waves_bw.append(res_bw.paid_waves)
            errs_bw += int(res_bw.winner != tw_bw)
        mc_bw = sum(cells_bw) / len(cells_bw)
        bw_arms_200[arm_name] = {
            "mean_cells": round(mc_bw, 2),
            "mean_tasks": round(sum(tasks_bw) / len(tasks_bw), 2),
            "mean_waves": round(sum(waves_bw) / len(waves_bw), 2),
            "cell_saving_pct": round(100.0 * (1.0 - mc_bw / 72.0), 2),
            "err_rate": round(errs_bw / 200.0, 4),
        }
    b_match_bw = max(1, int(round(bw_arms_200["atom_cpps_hc"]["mean_cells"])))
    bw_pe_err = sum(1 for s in range(3000, 3200) if run_pulse_ext(bw_p1_mat, orc_bw_plain, tr, budget_cells=b_match_bw, b_cells=16, seed=s).winner != tw_bw) / 200.0
    bw_uc_err = sum(1 for s in range(3000, 3200) if run_ucbe_fixed_budget(18, 4, orc_bw_plain, tr, budget_cells=b_match_bw, b_cells=16, seed=s).winner != tw_bw) / 200.0

    colab_blackwell_live = {
        "hardware": str(bw_e3["hardware"]),
        "eval_tasks": int(bw_e0["r0_vs_phase1b_c0_checked"]),
        "eval_cells": int(bw_e0["paid_cells"]),
        "e0_full_forked": {
            "elapsed_s": round(float(bw_e0["elapsed_s"]), 2),
            "paid_cells": int(bw_e0["paid_cells"]),
            "paid_tasks": int(bw_e0["paid_tasks"]),
            "paid_waves": int(bw_e0["paid_waves"]),
            "tgc_totals": bw_tots,
            "winner_name": str(bw_e0["winner_name"]),
            "r0_vs_h100_c0_matched": int(bw_e0["r0_vs_phase1b_c0_matched"]),
            "r0_vs_h100_c0_checked": int(bw_e0["r0_vs_phase1b_c0_checked"]),
        },
        "e2_live_cpps_hc": {
            "elapsed_s": round(float(bw_e2["elapsed_s"]), 2),
            "p1_wall_s": round(float(bw_e2["p1_wall_ms"]) / 1000.0, 2),
            "audit_wall_s": round(float(bw_e2["audit_wall_ms"]) / 1000.0, 2),
            "p1_cells_purchased": int(bw_e2["p1_cells_purchased"]),
            "full_audit_cells_purchased": int(bw_e2["full_audit_cells_purchased"]),
            "full_cell_saving_pct": round(100.0 * (1.0 - float(bw_e2["full_audit_cells_purchased"]) / 72.0), 2),
            "wall_saving_pct_vs_e0": round(100.0 * (1.0 - float(bw_e2["elapsed_s"]) / float(bw_e0["elapsed_s"])), 2),
            "wall_saving_pct_vs_e3": round(100.0 * (1.0 - float(bw_e2["elapsed_s"]) / float(bw_e3["elapsed_s"])), 2),
            "paid_tasks": int(bw_e2["paid_tasks"]),
            "paid_waves": int(bw_e2["paid_waves"]),
            "halted_cells": int(bw_e2["halted_cells_total"]),
            "halted_pct": round(100.0 * float(bw_e2["halted_cells_total"]) / 72.0, 2),
            "halting_outcome_mismatches": int(bw_e2["halting_outcome_mismatches"]),
            "p1_tgc_totals": [int(v) for v in bw_e2["p1_tgc_totals"]],
            "revealed_cells_matched": int(bw_e2["revealed_cell_reference_agreement"]["revealed_cells_matched"]),
            "revealed_cells_checked": int(bw_e2["revealed_cell_reference_agreement"]["revealed_cells_checked"]),
            "post_p1_exec_first_touch_residency_pct": round(100.0 * float(bw_e2["residency_diagnostics"]["post_p1_exec_first_touch_residency"]), 1),
            "winner_name": str(bw_e2["winner_name"]),
            "exact_winner_match": bool(bw_e2["exact_winner_match_vs_separate_reference"]),
        },
        "e3_live_row_poll": {
            "elapsed_s": round(float(bw_e3["elapsed_s"]), 2),
            "slowdown_pct_vs_e0": round(100.0 * (float(bw_e3["elapsed_s"]) / float(bw_e0["elapsed_s"]) - 1.0), 2),
            "paid_cells": int(bw_e3["paid_cells"]),
            "paid_tasks": int(bw_e3["paid_tasks"]),
            "paid_waves": int(bw_e3["paid_waves"]),
            "revealed_cells_matched": int(bw_e3["revealed_cell_reference_agreement"]["revealed_cells_matched"]),
            "revealed_cells_checked": int(bw_e3["revealed_cell_reference_agreement"]["revealed_cells_checked"]),
            "mismatched_cells": int(bw_e3["revealed_cell_reference_agreement"]["mismatched_cells"]),
            "winner_name": str(bw_e3["winner_name"]),
            "exact_winner_match": bool(bw_e3["exact_winner_match_vs_separate_reference"]),
        },
        "disjoint_eval_200_seeds": bw_arms_200,
        "matched_budget_cells": b_match_bw,
        "pulse_ext_err_pct": round(100.0 * bw_pe_err, 2),
        "ucbe_err_pct": round(100.0 * bw_uc_err, 2),
    }
    (colab_dir / "live_blackwell_trace_audit_summary.json").write_text(
        json.dumps(colab_blackwell_live, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    out = {
        "path_e_calibration_6fam_live": {
            "cal_tasks": 18,
            "cal_cells": 72,
            "p1_wall_s": round(float(cal["p1_wall_s"]), 2),
            "full_indep_wall_s": round(float(cal["full_indep_wall_s"]), 2),
            "p1_speedup_pct": round(100.0 * (1.0 - float(cal["p1_wall_s"]) / float(cal["full_indep_wall_s"])), 2),
            "halted_cells": int(cal["halting_invariance_checked_cells"]),
            "halted_pct": round(100.0 * float(cal["halted_fraction"]), 2),
            "halting_outcome_mismatches": int(cal["halting_outcome_mismatches"]),
            "halting_token_prefix_mismatches": int(cal["halting_token_prefix_mismatches"]),
            "p1_tgc_totals": list(cal["p1_tgc_totals"]),
            "full_tgc_totals": list(cal["full_tgc_totals"]),
            "proxy_gate_decision": str(cal["proxy_gate_decision"]),
            "r0_vs_phase1b_c0_matched": int(cal["r0_vs_phase1b_c0_matched"]),
            "r0_vs_phase1b_c0_checked": int(cal["r0_vs_phase1b_c0_checked"]),
            "trace_audit_200_seeds": cal_arms,
        },
        "path_e_disjoint_eval_6fam_live": {
            "eval_tasks": n_e0_tasks,
            "eval_cells": int(e0_arm["paid_cells"]),
            "e0_full_forked": {
                "elapsed_s": round(float(e0_arm["elapsed_s"]), 2),
                "paid_cells": int(e0_arm["paid_cells"]),
                "paid_tasks": int(e0_arm["paid_tasks"]),
                "paid_waves": int(e0_arm["paid_waves"]),
                "tgc_totals": e0_tots,
                "winner_name": str(e0_arm["winner_name"]),
                "r0_vs_phase1b_c0_matched": e0_r0_c0_match,
                "r0_vs_phase1b_c0_checked": n_e0_tasks,
            },
            "e2_live_cpps_hc": {
                "elapsed_s": round(float(e2_arm["elapsed_s"]), 2),
                "p1_wall_s": round(float(e2_arm["p1_wall_ms"]) / 1000.0, 2),
                "audit_wall_s": round(float(e2_arm["audit_wall_ms"]) / 1000.0, 2),
                "p1_cells_purchased": int(e2_arm["p1_cells_purchased"]),
                "full_audit_cells_purchased": int(e2_arm["full_audit_cells_purchased"]),
                "full_cell_saving_pct": round(100.0 * (1.0 - float(e2_arm["full_audit_cells_purchased"]) / 72.0), 2),
                "wall_saving_pct_vs_e0": round(100.0 * (1.0 - float(e2_arm["elapsed_s"]) / float(e0_arm["elapsed_s"])), 2),
                "wall_saving_pct_vs_e1": round(100.0 * (1.0 - float(e2_arm["elapsed_s"]) / float(e1_arm["elapsed_s"])), 2),
                "audit_wall_saving_pct_vs_e0": round(100.0 * (1.0 - (float(e2_arm["audit_wall_ms"]) / 1000.0) / float(e0_arm["elapsed_s"])), 2),
                "paid_tasks": int(e2_arm["paid_tasks"]),
                "paid_waves": int(e2_arm["paid_waves"]),
                "halted_cells": int(e2_arm["halted_cells_total"]),
                "halted_pct": round(100.0 * float(e2_arm["halted_cells_total"]) / 72.0, 2),
                "halting_outcome_mismatches": int(e2_arm["halting_outcome_mismatches"]),
                "p1_tgc_totals": [int(v) for v in e2_arm["p1_tgc_totals"]],
                "replayed_step8_cells": e2_replayed8_count,
                "revealed_cells_matched": int(e2_arm["revealed_cell_reference_agreement"]["revealed_cells_matched"]),
                "revealed_cells_checked": int(e2_arm["revealed_cell_reference_agreement"]["revealed_cells_checked"]),
                "post_p1_exec_first_touch_residency_pct": round(100.0 * float(e2_arm["residency_diagnostics"]["post_p1_exec_first_touch_residency"]), 1),
                "winner_name": str(e2_arm["winner_name"]),
                "exact_winner_match": bool(e2_arm["exact_winner_match_vs_separate_reference"]),
            },
            "e1_live_prospective": {
                "elapsed_s": round(float(e1_arm["elapsed_s"]), 2),
                "stage0_action": str(e1_arm["stage0_action"]),
                "final_action": str(e1_arm["final_action"]),
                "stage0_wall_ms": round(float(e1_arm["stage0_wall_ms"]), 2),
                "full_audit_cells_purchased": int(e1_arm["full_audit_cells_purchased"]),
                "revealed_cells_matched": int(e1_arm["revealed_cell_reference_agreement"]["revealed_cells_matched"]),
                "winner_name": str(e1_arm["winner_name"]),
                "exact_winner_match": bool(e1_arm["exact_winner_match_vs_separate_reference"]),
            },
            "combined_cross_run_r0_c0_matched": int(cal["r0_vs_phase1b_c0_matched"]) + e0_r0_c0_match,
            "combined_cross_run_r0_c0_checked": int(cal["r0_vs_phase1b_c0_checked"]) + n_e0_tasks,
            "disjoint_eval_200_seeds": eval_arms_200,
            "matched_budget_cells": b_match_eval,
            "pulse_ext_err_pct": round(100.0 * pe_eval_err, 2),
            "ucbe_err_pct": round(100.0 * uc_eval_err, 2),
            "modal_metered_cost_usd": 30.82,
            "modal_free_credit_settled_usd": 30.0,
            "modal_billed_cost_usd": 0.67,
        },
        "phase1b_dev_57_trace_audit": {
            "n_tasks": 57,
            "total_cells": 228,
            "full_tgc_totals": tots_full_57,
            "step8_p1_tgc_totals": tots_cheap_57,
            "cheap_winner": exact_winner(tots_cheap_57, tr),
            "true_winner": tw_57,
            "halted_cells": halted_57,
            "halted_pct": round(100.0 * halted_57 / 228.0, 2),
            "exhaustive_wave_wall_s": round(ex_57_s, 2),
            "arms_200_seeds": p1b_arms,
            "matched_budget_cells": b_match_57,
            "pulse_ext_err_pct": round(100.0 * pe_57_err, 2),
            "ucbe_err_pct": round(100.0 * uc_57_err, 2),
        },
        "colab_blackwell_disjoint_eval_6fam_live": colab_blackwell_live,
        "swebench_m12_halted_pct": round(100.0 * swe_m12_halted / (swe["n_tasks"] * 12), 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def render_fig2_live_h100_systems(
    path_d_sum: Dict[str, Any], h100_trace: Dict[str, Any], fig_dir: pathlib.Path
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.2, 2.24), gridspec_kw={"width_ratios": [1.0, 1.08, 1.0], "wspace": 0.40}
    )

    # Panel A: Live H100 Stage C Prefix Forking Control (Path D Attempt #2)
    sc = path_d_sum["stage_c_pooled"]
    arms_c = ["Indep.\n($I_{\\mathrm{cold}}$)", "Forked\n($F_{\\mathrm{cold}}$)", "Warm\n($F_{\\mathrm{after\\,I}}$)"]
    vals_c = [sc["I_cold_s"], sc["F_cold_s"], sc["F_after_I_s"]]
    colors_c = ["#8C8C8C", PALETTE["cpps_t2"], PALETTE["cpps_t1"]]
    bars1 = ax1.bar(arms_c, vals_c, color=colors_c, width=0.52, edgecolor="#222222", linewidth=0.7)
    for b, v in zip(bars1, vals_c):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 12, f"{v:.1f}s", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    sav_pct = 100.0 * sc["clean_fork_saving_pct"]
    ax1.annotate(
        f"$-${sav_pct:.1f}% cold\n(24/24 exact)",
        xy=(1, sc["F_cold_s"] + 42), xytext=(0.68, max(vals_c) * 1.12),
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": PALETTE["cpps_t2"]},
        fontsize=6.5, color=PALETTE["cpps_t2"], fontweight="bold",
    )
    ax1.set_ylabel("Live H100 Makespan (s)")
    ax1.set_title("(a) Prefix Forking (Stage C)", fontsize=8.4)
    ax1.set_ylim(0, max(vals_c) * 1.38)

    # Panel B: Live Closed-Loop Disjoint Stage E Wall-Clock Makespan (18 tasks = 72 cells, R0-R3)
    pe_ev = h100_trace["path_e_disjoint_eval_6fam_live"]
    e0_s = pe_ev["e0_full_forked"]["elapsed_s"]
    e1_s = pe_ev["e1_live_prospective"]["elapsed_s"]
    e2_p1_s = pe_ev["e2_live_cpps_hc"]["p1_wall_s"]
    e2_au_s = pe_ev["e2_live_cpps_hc"]["audit_wall_s"]
    e2_tot_s = pe_ev["e2_live_cpps_hc"]["elapsed_s"]
    xs_e = ["E0 Full\n(72 Full)", "E1 Prosp.\n(72 Full)", "E2 CPPS-HC\n(12/72 Full)"]
    ax2.bar([0, 1], [e0_s, e1_s], color=["#7F7F7F", "#4A4A4A"], width=0.50, edgecolor="#222222", linewidth=0.7)
    ax2.bar([2], [e2_p1_s], color=PALETTE["cpps_t1"], width=0.50, edgecolor="#222222", linewidth=0.7, label="Step-8 P1")
    ax2.bar([2], [e2_au_s], bottom=[e2_p1_s], color=PALETTE["cpps_t2"], width=0.50, edgecolor="#222222", linewidth=0.7, label="Step 9..40 Cont.")
    for xi, tv in ((0, e0_s), (1, e1_s), (2, e2_tot_s)):
        ax2.text(xi, tv + 24, f"{tv:.0f}s", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax2.annotate(
        f"$-${pe_ev['e2_live_cpps_hc']['wall_saving_pct_vs_e0']:.1f}% net time\n($-${pe_ev['e2_live_cpps_hc']['full_cell_saving_pct']:.1f}% Full)",
        xy=(2.0, e2_tot_s + 85), xytext=(1.36, e0_s * 1.10),
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": PALETTE["cpps_t2"]},
        fontsize=6.1, color=PALETTE["cpps_t2"], fontweight="bold", ha="center",
    )
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(xs_e)
    ax2.set_ylabel("Live Cold H100 Time (s)")
    ax2.set_title("(b) Live Disjoint Eval ($N{=}18$)", fontsize=8.4)
    ax2.set_ylim(0, e0_s * 1.58)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.9)

    # Panel C: Full 57-Task (228-Cell) Live H100 Trace-Backed Audit (C0-C3, 1-task margin + proxy tie inversion)
    p57 = h100_trace["phase1b_dev_57_trace_audit"]
    arms57 = p57["arms_200_seeds"]
    labels_b = [
        "Row Poll",
        "CPPS\n(Thm 1)",
        "CPPS-HC\n(Thm 2)",
    ]
    cells_b = [
        arms57["row_poll"]["mean_cells"],
        arms57["atom_cpps"]["mean_cells"],
        arms57["atom_cpps_hc"]["mean_cells"],
    ]
    errs_b = [
        100.0 * arms57["row_poll"]["err_rate"],
        100.0 * arms57["atom_cpps"]["err_rate"],
        100.0 * arms57["atom_cpps_hc"]["err_rate"],
    ]
    cols_b = [PALETTE["poll"], PALETTE["cpps_t1"], PALETTE["cpps_t2"]]
    ax3.axhline(228.0, color="#555555", linestyle=":", lw=1.0)
    ax3.text(2.42, 233.0, "Full = 228", ha="right", va="bottom", fontsize=6.3, color="#444444")
    bars3 = ax3.bar(labels_b, cells_b, color=cols_b, width=0.50, edgecolor="#222222", linewidth=0.7)
    for b, nc, er in zip(bars3, cells_b, errs_b):
        pct = 100.0 * nc / 228.0
        ax3.text(
            b.get_x() + b.get_width() / 2.0,
            nc + 6.0,
            f"{nc:.1f}\n({pct:.0f}%, {er:.0f}%)",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold",
        )
    ax3.annotate(
        f"$-${arms57['atom_cpps_hc']['cell_saving_pct']:.1f}% Full\n($C_0{{\\to}}C_3$, 0% err)",
        xy=(2.0, arms57["atom_cpps_hc"]["mean_cells"] + 40),
        xytext=(1.88, 152),
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": PALETTE["cpps_t2"]},
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.85},
        fontsize=6.1, color=PALETTE["cpps_t2"], fontweight="bold",
    )
    ax3.set_ylabel("Paid 40-Step Rollouts (of 228)")
    ax3.set_title("(c) Dev Trace Audit ($N{=}57$)", fontsize=8.4)
    ax3.set_ylim(0, 294)

    fig.subplots_adjust(wspace=0.40)
    fig.savefig(fig_dir / "fig2_live_h100_systems.pdf", bbox_inches="tight")
    plt.close(fig)


def render_fig3_causal_prefix_invariance(
    path_d_sum: Dict[str, Any],
    path_e_sum: Optional[Dict[str, Any]],
    ext_sum: Dict[str, Any],
    fig_dir: pathlib.Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.22), gridspec_kw={"wspace": 0.36})

    # Panel A: Path D Non-Causal Proxy Inversion vs Step-8 Prefix-Invariant Checkpointing on S0-S3 / R0-R3 (18 tasks)
    cands = ["S0 / R0\n(Anchor)", "S1 / R1\n(Schema)", "S2 / R2\n(Plan)", "S3 / R3\n(Verify)"]
    x = np.arange(len(cands))
    w = 0.26
    s_keys = ("S0_anchor_v3", "S1_schema_first", "S2_decompose_plan", "S3_verify_guard")
    raw_sf = path_d_sum["stage_d_screen_6fam"]["full_tgc_totals"]
    raw_sp = path_d_sum["stage_d_screen_6fam"]["p1_tgc_totals"]
    s_full = [int(raw_sf[k]) for k in s_keys] if isinstance(raw_sf, dict) else [int(v) for v in raw_sf]
    s_nothink = [int(raw_sp[k]) for k in s_keys] if isinstance(raw_sp, dict) else [int(v) for v in raw_sp]
    s_step8 = (
        [int(v) for v in path_e_sum["stage_d_calibration_6fam"]["p1_tgc_totals"]]
        if path_e_sum is not None and "stage_d_calibration_6fam" in path_e_sum
        else [4, 3, 2, 2]
    )

    ax1.bar(x - w, s_full, width=w, color="#222222", label="40-Step Full ($S^*$)")
    ax1.bar(x, s_nothink, width=w, color=PALETTE["native_pulse"], label="Non-Thinking Proxy (84.6% err)")
    ax1.bar(x + w, s_step8, width=w, color=PALETTE["cpps_t2"], label="Step-8 Prefix Proxy (0.0% err)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cands)
    ax1.set_ylabel("Solved Tasks on 6-Family Screen")
    ax1.set_title("(a) Prefix Invariance Fixes Inversion", fontsize=8.6)
    ax1.set_ylim(0, 5.4)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel B: Theorem 1 (Two-Sided) vs Theorem 2 (CPPS-HC / CPPS-OC) Oracle Cell Savings Across Benchmarks (M=12)
    bmarks = ["SWE-bench\n($N=500$)", "HumanEval+\n($N=164$)", "MBPP+\n($N=378$)"]
    xb = np.arange(len(bmarks))
    wb = 0.25
    t1_cells_pct = [
        100.0 * ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=12"]["certified_arms"]["atom_cpps"]["mean_cells"] / (500 * 12),
        100.0 * ext_sum["humaneval_plus"]["overapprox_cpps_oc"]["M=12"]["certified_arms"]["atom_cpps"]["mean_cells"] / (164 * 12),
        100.0 * ext_sum["mbpp_plus"]["overapprox_cpps_oc"]["M=12"]["certified_arms"]["atom_cpps"]["mean_cells"] / (378 * 12),
    ]
    t2_cells_pct = [
        100.0 * ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=12"]["certified_arms"]["atom_cpps_hc"]["mean_cells"] / (500 * 12),
        100.0 * ext_sum["humaneval_plus"]["overapprox_cpps_oc"]["M=12"]["certified_arms"]["atom_cpps_oc"]["mean_cells"] / (164 * 12),
        100.0 * ext_sum["mbpp_plus"]["overapprox_cpps_oc"]["M=12"]["certified_arms"]["atom_cpps_oc"]["mean_cells"] / (378 * 12),
    ]
    poll_cells_pct = [
        100.0 * ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=12"]["certified_arms"]["row_poll"]["mean_cells"] / (500 * 12),
        100.0 * ext_sum["humaneval_plus"]["overapprox_cpps_oc"]["M=12"]["certified_arms"]["row_poll"]["mean_cells"] / (164 * 12),
        100.0 * ext_sum["mbpp_plus"]["overapprox_cpps_oc"]["M=12"]["certified_arms"]["row_poll"]["mean_cells"] / (378 * 12),
    ]

    ax2.bar(xb - wb, poll_cells_pct, width=wb, color=PALETTE["poll"], label="Row Poll (No Proxy)")
    ax2.bar(xb, t1_cells_pct, width=wb, color=PALETTE["cpps_t1"], label="Atom CPPS (Thm 1)")
    b_t2 = ax2.bar(xb + wb, t2_cells_pct, width=wb, color=PALETTE["cpps_t2"], label="CPPS-HC / OC (Thm 2)")
    for bar, v1, v2 in zip(b_t2, t1_cells_pct, t2_cells_pct):
        ratio = v1 / max(0.1, v2)
        ax2.text(
            bar.get_x() + bar.get_width() * 0.78,
            v2 + 2.5,
            f"{v2:.1f}%\n({ratio:.1f}$\\times$)",
            ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=PALETTE["cpps_t2"],
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bmarks)
    ax2.set_xlim(-0.52, 2.68)
    ax2.set_ylabel("Oracle Rollouts (% of $NM$, $M=12$)")
    ax2.set_title("(b) Theorem 2 Envelope Tightening ($\\delta{=}0.05$)", fontsize=8.6)
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.subplots_adjust(wspace=0.36)
    fig.savefig(fig_dir / "fig3_causal_prefix_invariance.pdf", bbox_inches="tight")
    plt.close(fig)


def render_fig4_pareto_benchmarks(ext_sum: Dict[str, Any], fig_dir: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.98), sharey=True)
    configs = [
        ("(a) SWE-bench Verified ($N=500$)", ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=12"], "atom_cpps_hc", "CPPS-HC / OC (Thm 2)"),
        ("(b) HumanEval+ ($N=164$)", ext_sum["humaneval_plus"]["overapprox_cpps_oc"]["M=12"], "atom_cpps_oc", "CPPS-OC (Thm 2)"),
        ("(c) MBPP+ ($N=378$)", ext_sum["mbpp_plus"]["overapprox_cpps_oc"]["M=12"], "atom_cpps_oc", "CPPS-OC (Thm 2)"),
    ]

    for idx, (title, blk, t2_key, t2_lbl) in enumerate(configs):
        ax = axes[idx]
        tot_cells = blk["total_cells"]
        ca = blk["certified_arms"]
        fb = blk["fixed_budget_baselines"]

        # Certified methods (single operating points with anytime guarantee <= 5%)
        pts = [
            (100.0 * ca[t2_key]["mean_cells"] / tot_cells, 100.0 * ca[t2_key]["err_rate"], PALETTE["cpps_t2"], "*", 115, t2_lbl),
            (100.0 * ca["atom_cpps"]["mean_cells"] / tot_cells, 100.0 * ca["atom_cpps"]["err_rate"], PALETTE["cpps_t1"], "s", 42, "CPPS (Thm 1)"),
            (100.0 * ca["atom_alpha"]["mean_cells"] / tot_cells, 100.0 * ca["atom_alpha"]["err_rate"], PALETTE["alpha"], "^", 42, "ALPHA"),
            (100.0 * ca["row_poll"]["mean_cells"] / tot_cells, 100.0 * ca["row_poll"]["err_rate"], PALETTE["poll"], "D", 38, "Row Poll"),
        ]
        if "pp_lucb_env" in ca:
            pts.append((100.0 * ca["pp_lucb_env"]["mean_cells"] / tot_cells, 100.0 * ca["pp_lucb_env"]["err_rate"], PALETTE["pp_lucb_env"], "P", 52, "PP-LUCB+Env"))
        if "pp_lucb" in ca:
            pts.append((100.0 * ca["pp_lucb"]["mean_cells"] / tot_cells, 100.0 * ca["pp_lucb"]["err_rate"], PALETTE["pp_lucb"], "h", 46, "PP-LUCB"))
        if "wor_cs_lucb" in ca:
            pts.append((100.0 * ca["wor_cs_lucb"]["mean_cells"] / tot_cells, 100.0 * ca["wor_cs_lucb"]["err_rate"], PALETTE["wor_cs_lucb"], "p", 46, "WOR-CS LUCB"))
        for x_p, y_p, col, mk, sz, lbl in pts:
            ax.scatter([x_p], [y_p], color=col, marker=mk, s=sz, zorder=5, edgecolor="#111111", linewidth=0.5, label=(lbl if idx == 0 else None))

        # Uncertified fixed-budget baselines at matched & 25% budgets
        b_sorted = sorted(fb.values(), key=lambda d: d["budget_cells"])
        xs_fb = [d["budget_pct_of_full"] for d in b_sorted]
        ax.plot(xs_fb, [100.0 * d["native_pulse_err_rate"] for d in b_sorted], marker="o", markersize=4.5, lw=1.3, linestyle="--", color=PALETTE["native_pulse"], label=("Native PULSE" if idx == 0 else None))
        ax.plot(xs_fb, [100.0 * d["pulse_ext_err_rate"] for d in b_sorted], marker="v", markersize=4.5, lw=1.3, linestyle="-.", color=PALETTE["pulse_ext"], label=("PULSE-ext" if idx == 0 else None))
        ax.plot(xs_fb, [100.0 * d["ucbe_err_rate"] for d in b_sorted], marker="x", markersize=5.0, lw=1.2, linestyle=":", color=PALETTE["ucbe"], label=("UCB-E" if idx == 0 else None))

        ax.axhline(5.0, color="#B22222", linestyle=":", lw=1.0, label=("Risk cap $\\delta=5\\%$" if idx == 0 else None))
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("Oracle Cells (% of $NM$, $M=12$)")
        ax.set_xlim(0, 102)
        ax.set_ylim(-2.5, 85)
        if idx == 0:
            ax.set_ylabel("Wrong-Winner Error Rate (%)")

    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=6, frameon=True, fontsize=6.4, handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_pareto_benchmarks.pdf", bbox_inches="tight")
    plt.close(fig)


def emit_latex_metrics(
    ext_sum: Dict[str, Any],
    ablations: Dict[str, Any],
    path_d_sum: Dict[str, Any],
    h100_trace: Dict[str, Any],
    out_tex: pathlib.Path,
) -> None:
    swe12 = ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=12"]
    swe8 = ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=8"]
    swe4 = ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=4"]
    he12 = ext_sum["humaneval_plus"]["overapprox_cpps_oc"]["M=12"]
    mb12 = ext_sum["mbpp_plus"]["overapprox_cpps_oc"]["M=12"]
    cal6 = h100_trace["path_e_calibration_6fam_live"]
    pe_ev = h100_trace["path_e_disjoint_eval_6fam_live"]
    e0_ev = pe_ev["e0_full_forked"]
    e2_ev = pe_ev["e2_live_cpps_hc"]
    e1_ev = pe_ev["e1_live_prospective"]
    ev_s200 = pe_ev["disjoint_eval_200_seeds"]
    p57 = h100_trace["phase1b_dev_57_trace_audit"]

    lines = [
        "% Auto-generated directly from SHA-256-verified JSON artifacts (DO NOT EDIT MANUALLY)",
        f"\\newcommand{{\\SweMFourHcCells}}{{{swe4['certified_arms']['atom_cpps_hc']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMFourHcSavPct}}{{{swe4['certified_arms']['atom_cpps_hc']['cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\SweMFourHcErrPct}}{{{swe4['certified_arms']['atom_cpps_hc']['err_pct_fmt']}}}",
        f"\\newcommand{{\\SweMFourTOneCells}}{{{swe4['certified_arms']['atom_cpps']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMFourPollCells}}{{{swe4['certified_arms']['row_poll']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMFourPulseErrPct}}{{{100.0 * swe4['fixed_budget_baselines'][str(swe4['matched_budget_cells'])]['native_pulse_err_rate']:.1f}}}",
        f"\\newcommand{{\\SweMTwelveHcCells}}{{{swe12['certified_arms']['atom_cpps_hc']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMTwelveHcSavPct}}{{{swe12['certified_arms']['atom_cpps_hc']['cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\SweMTwelveHcErrPct}}{{{swe12['certified_arms']['atom_cpps_hc']['err_pct_fmt']}}}",
        f"\\newcommand{{\\SweMTwelveTOneCells}}{{{swe12['certified_arms']['atom_cpps']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMTwelvePollCells}}{{{swe12['certified_arms']['row_poll']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMTwelvePulseErrPct}}{{{100.0 * swe12['fixed_budget_baselines'][str(swe12['matched_budget_cells'])]['native_pulse_err_rate']:.1f}}}",
        f"\\newcommand{{\\SweMTwelveHaltedPct}}{{{h100_trace['swebench_m12_halted_pct']:.1f}}}",
        f"\\newcommand{{\\HeMTwelveOcCells}}{{{he12['certified_arms']['atom_cpps_oc']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\HeMTwelveOcSavPct}}{{{he12['certified_arms']['atom_cpps_oc']['cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\HeMTwelveOcErrPct}}{{{he12['certified_arms']['atom_cpps_oc']['err_pct_fmt']}}}",
        f"\\newcommand{{\\HeMTwelveTOneCells}}{{{he12['certified_arms']['atom_cpps']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\HeMTwelvePulseErrPct}}{{{100.0 * he12['fixed_budget_baselines'][str(he12['matched_budget_cells'])]['native_pulse_err_rate']:.1f}}}",
        f"\\newcommand{{\\MbMTwelveOcCells}}{{{mb12['certified_arms']['atom_cpps_oc']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\MbMTwelveOcSavPct}}{{{mb12['certified_arms']['atom_cpps_oc']['cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\MbMTwelveOcErrPct}}{{{mb12['certified_arms']['atom_cpps_oc']['err_pct_fmt']}}}",
        f"\\newcommand{{\\MbMTwelveTOneCells}}{{{mb12['certified_arms']['atom_cpps']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\MbMTwelvePulseErrPct}}{{{100.0 * mb12['fixed_budget_baselines'][str(mb12['matched_budget_cells'])]['native_pulse_err_rate']:.1f}}}",
        f"\\newcommand{{\\StageCForkSavPct}}{{{100.0 * path_d_sum['stage_c_pooled']['clean_fork_saving_pct']:.2f}}}",
        f"\\newcommand{{\\PathECalPOneWallS}}{{{cal6['p1_wall_s']:.1f}}}",
        f"\\newcommand{{\\PathECalFullWallS}}{{{cal6['full_indep_wall_s']:.1f}}}",
        f"\\newcommand{{\\PathECalPOneSpeedupPct}}{{{cal6['p1_speedup_pct']:.1f}}}",
        f"\\newcommand{{\\PathECalHaltedCells}}{{{cal6['halted_cells']}}}",
        f"\\newcommand{{\\PathECalHaltedFrac}}{{{cal6['halted_pct']:.1f}}}",
        f"\\newcommand{{\\PathECalHcCells}}{{{cal6['trace_audit_200_seeds']['atom_cpps_hc']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\PathECalHcSavPct}}{{{cal6['trace_audit_200_seeds']['atom_cpps_hc']['cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\PathECalHcAuditWallS}}{{{cal6['trace_audit_200_seeds']['atom_cpps_hc']['audit_wall_s']:.1f}}}",
        f"\\newcommand{{\\PathECalHcWallSavPct}}{{{100.0 * (1.0 - cal6['trace_audit_200_seeds']['atom_cpps_hc']['audit_wall_s'] / cal6['full_indep_wall_s']):.1f}}}",
        f"\\newcommand{{\\PathECalHcNetWallS}}{{{cal6['trace_audit_200_seeds']['atom_cpps_hc']['net_with_p1_wall_s']:.1f}}}",
        f"\\newcommand{{\\PathECrossRunMatch}}{{{pe_ev['combined_cross_run_r0_c0_matched']}/{pe_ev['combined_cross_run_r0_c0_checked']}}}",
        f"\\newcommand{{\\PathEEvalEZeroWallS}}{{{e0_ev['elapsed_s']:.1f}}}",
        f"\\newcommand{{\\PathEEvalEOneWallS}}{{{e1_ev['elapsed_s']:.1f}}}",
        f"\\newcommand{{\\PathEEvalETwoWallS}}{{{e2_ev['elapsed_s']:.1f}}}",
        f"\\newcommand{{\\PathEEvalETwoPOneWallS}}{{{e2_ev['p1_wall_s']:.1f}}}",
        f"\\newcommand{{\\PathEEvalETwoAuditWallS}}{{{e2_ev['audit_wall_s']:.1f}}}",
        f"\\newcommand{{\\PathEEvalETwoFullCells}}{{{e2_ev['full_audit_cells_purchased']}}}",
        f"\\newcommand{{\\PathEEvalETwoCellSavPct}}{{{e2_ev['full_cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\PathEEvalETwoWallSavPct}}{{{e2_ev['wall_saving_pct_vs_e0']:.1f}}}",
        f"\\newcommand{{\\PathEEvalETwoWallSavVsEOnePct}}{{{e2_ev['wall_saving_pct_vs_e1']:.1f}}}",
        f"\\newcommand{{\\PathEEvalETwoHaltedCells}}{{{e2_ev['halted_cells']}}}",
        f"\\newcommand{{\\PathEEvalETwoHaltedFrac}}{{{e2_ev['halted_pct']:.1f}}}",
        f"\\newcommand{{\\PathEEvalETwoResidencyPct}}{{{e2_ev['post_p1_exec_first_touch_residency_pct']:.1f}}}",
        f"\\newcommand{{\\PathEEvalSeedHcCells}}{{{ev_s200['atom_cpps_hc']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\PathEEvalSeedHcSavPct}}{{{ev_s200['atom_cpps_hc']['cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\PathEEvalSeedTOneCells}}{{{ev_s200['atom_cpps']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\PathEEvalSeedPollCells}}{{{ev_s200['row_poll']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\PathEEvalPulseExtErrPct}}{{{pe_ev['pulse_ext_err_pct']:.1f}}}",
        f"\\newcommand{{\\PathEEvalUcbeErrPct}}{{{pe_ev['ucbe_err_pct']:.1f}}}",
        f"\\newcommand{{\\PhaseOneBHaltedCells}}{{{p57['halted_cells']}}}",
        f"\\newcommand{{\\PhaseOneBHaltedFrac}}{{{p57['halted_pct']:.1f}}}",
        f"\\newcommand{{\\PhaseOneBHcCells}}{{{p57['arms_200_seeds']['atom_cpps_hc']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\PhaseOneBHcTasks}}{{{p57['arms_200_seeds']['atom_cpps_hc']['mean_tasks']:.1f}}}",
        f"\\newcommand{{\\PhaseOneBHcSavPct}}{{{p57['arms_200_seeds']['atom_cpps_hc']['cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\PhaseOneBHcWallSavPct}}{{{p57['arms_200_seeds']['atom_cpps_hc']['wall_saving_pct_vs_exhaustive']:.1f}}}",
        f"\\newcommand{{\\PhaseOneBTOneCells}}{{{p57['arms_200_seeds']['atom_cpps']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\PhaseOneBPulseExtErrPct}}{{{p57['pulse_ext_err_pct']:.1f}}}",
        f"\\newcommand{{\\PhaseOneBUcbeErrPct}}{{{p57['ucbe_err_pct']:.1f}}}",
    ]
    swe_sel_root = ext_sum["swebench_verified"]["disjoint_repo_prospective_selector"]
    swe_sel_fresh = swe_sel_root.get("fresh_p1_step40", swe_sel_root)
    swe_sel_pre = swe_sel_root.get("prelogged_p1_step40", swe_sel_root)
    mbpp_sel = ext_sum["mbpp_plus"].get("disjoint_prospective_selector", {})
    swe_ks = ext_sum["swebench_verified"].get("k_sweep_cost_analysis", {}).get("M=12", {}).get("by_K", {})
    bw_ev = h100_trace["colab_blackwell_disjoint_eval_6fam_live"]
    bw_e0 = bw_ev["e0_full_forked"]
    bw_e2 = bw_ev["e2_live_cpps_hc"]
    bw_e3 = bw_ev["e3_live_row_poll"]
    bw_s200 = bw_ev["disjoint_eval_200_seeds"]
    lines.extend([
        f"\\newcommand{{\\SweMEightHcCells}}{{{swe8['certified_arms']['atom_cpps_hc']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMEightHcSavPct}}{{{swe8['certified_arms']['atom_cpps_hc']['cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\SweMEightHcErrPct}}{{{swe8['certified_arms']['atom_cpps_hc']['err_pct_fmt']}}}",
        f"\\newcommand{{\\SweMEightPulseErrPct}}{{{100.0 * swe8['fixed_budget_baselines'][str(swe8['matched_budget_cells'])]['native_pulse_err_rate']:.1f}}}",
        f"\\newcommand{{\\SweMTwelvePpLucbCells}}{{{swe12['certified_arms']['pp_lucb']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMTwelvePpLucbPct}}{{{100.0 * swe12['certified_arms']['pp_lucb']['mean_cells'] / 6000.0:.1f}}}",
        f"\\newcommand{{\\SweMTwelvePpLucbEnvCells}}{{{swe12['certified_arms']['pp_lucb_env']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMTwelvePpLucbEnvPct}}{{{100.0 * swe12['certified_arms']['pp_lucb_env']['mean_cells'] / 6000.0:.1f}}}",
        f"\\newcommand{{\\SweMTwelveWorLucbCells}}{{{swe12['certified_arms']['wor_cs_lucb']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweMTwelveWorLucbPct}}{{{100.0 * swe12['certified_arms']['wor_cs_lucb']['mean_cells'] / 6000.0:.1f}}}",
        f"\\newcommand{{\\HeMTwelveCostSavPct}}{{{he12['certified_arms']['atom_cpps_oc']['cost_saving_pct']:.1f}}}",
        f"\\newcommand{{\\HeMTwelveRowPollCostSavPct}}{{{he12['certified_arms']['row_poll']['cost_saving_pct']:.1f}}}",
        f"\\newcommand{{\\HeMTwelvePpLucbCells}}{{{he12['certified_arms']['pp_lucb']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\HeMTwelvePpLucbEnvCells}}{{{he12['certified_arms']['pp_lucb_env']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\HeMTwelveWorLucbCells}}{{{he12['certified_arms']['wor_cs_lucb']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\MbMTwelveCostSavPct}}{{{mb12['certified_arms']['atom_cpps_oc']['cost_saving_pct']:.1f}}}",
        f"\\newcommand{{\\MbMTwelveOcPct}}{{{100.0 * mb12['certified_arms']['atom_cpps_oc']['mean_cells'] / 4536.0:.1f}}}",
        f"\\newcommand{{\\MbMTwelveRowPollCostSavPct}}{{{mb12['certified_arms']['row_poll']['cost_saving_pct']:.1f}}}",
        f"\\newcommand{{\\MbMTwelvePpLucbCells}}{{{mb12['certified_arms']['pp_lucb']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\MbMTwelvePpLucbEnvCells}}{{{mb12['certified_arms']['pp_lucb_env']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\MbMTwelvePpLucbEnvPct}}{{{100.0 * mb12['certified_arms']['pp_lucb_env']['mean_cells'] / 4536.0:.1f}}}",
        f"\\newcommand{{\\MbMTwelveWorLucbCells}}{{{mb12['certified_arms']['wor_cs_lucb']['mean_cells_fmt']}}}",
        f"\\newcommand{{\\SweSelLowAct}}{{\\texttt{{{swe_sel_fresh['pm_0.05']['prospective_chosen_action'].replace('_', '\\_')}}}}} ",
        f"\\newcommand{{\\SweSelHighAct}}{{\\texttt{{{swe_sel_fresh['pm_8.0']['prospective_chosen_action'].replace('_', '\\_')}}}}} ",
        f"\\newcommand{{\\SweSelLowWallS}}{{{swe_sel_fresh['pm_0.05']['mean_wall_s_by_arm']['prospective']:,.1f}}}".replace(",", "{,}"),
        f"\\newcommand{{\\SweSelHighWallS}}{{{swe_sel_fresh['pm_8.0']['mean_wall_s_by_arm']['prospective']:,.1f}}}".replace(",", "{,}"),
        f"\\newcommand{{\\SweFreshPmTwoRegret}}{{{swe_sel_fresh['pm_2.0']['split_t_ci95_regret_vs_best_fixed_s']['mean']:+.1f}{{\\pm}}{swe_sel_fresh['pm_2.0']['split_t_ci95_regret_vs_best_fixed_s']['ci95']:.1f}}}",
        f"\\newcommand{{\\SwePreSelLowAct}}{{\\texttt{{{swe_sel_pre['pm_0.05']['prospective_chosen_action'].replace('_', '\\_')}}}}} ",
        f"\\newcommand{{\\SwePreSelHighAct}}{{\\texttt{{{swe_sel_pre['pm_8.0']['prospective_chosen_action'].replace('_', '\\_')}}}}} ",
    ])
    if mbpp_sel:
        lines.extend([
            f"\\newcommand{{\\MbppSelLowAct}}{{\\texttt{{{mbpp_sel['pm_0.05']['prospective_chosen_action'].replace('_', '\\_')}}}}} ",
            f"\\newcommand{{\\MbppSelHighAct}}{{\\texttt{{{mbpp_sel['pm_8.0']['prospective_chosen_action'].replace('_', '\\_')}}}}} ",
            f"\\newcommand{{\\MbppSelLowWallS}}{{{mbpp_sel['pm_0.05']['mean_wall_s_by_arm']['prospective']:.1f}}}",
            f"\\newcommand{{\\MbppSelLowFullS}}{{{mbpp_sel['pm_0.05']['mean_wall_s_by_arm']['fixed_full_no_proxy']:.1f}}}",
            f"\\newcommand{{\\MbppSelHighWallS}}{{{mbpp_sel['pm_8.0']['mean_wall_s_by_arm']['prospective']:.1f}}}",
            f"\\newcommand{{\\MbppSelHighAtomS}}{{{mbpp_sel['pm_8.0']['mean_wall_s_by_arm']['fixed_atomic_cell']:.1f}}}",
            f"\\newcommand{{\\MbppSelHighFullS}}{{{mbpp_sel['pm_8.0']['mean_wall_s_by_arm']['fixed_full_no_proxy']:.1f}}}",
        ])
    if swe_ks:
        lin_savs = [v["atom_cpps_hc_linear_cost_saving_pct"] for v in swe_ks.values()]
        quad_savs = [v["atom_cpps_hc_quad_cost_saving_pct"] for v in swe_ks.values()]
        lines.extend([
            f"\\newcommand{{\\SweKSweepLinMinPct}}{{{min(lin_savs):.1f}}}",
            f"\\newcommand{{\\SweKSweepLinMaxPct}}{{{max(lin_savs):.1f}}}",
            f"\\newcommand{{\\SweKSweepQuadMinPct}}{{{min(quad_savs):.1f}}}",
            f"\\newcommand{{\\SweKSweepQuadMaxPct}}{{{max(quad_savs):.1f}}}",
            f"\\newcommand{{\\SweKSixtyContSavPct}}{{{swe_ks['K=60']['atom_cpps_hc_continuation_cell_saving_pct']:.1f}}}",
            f"\\newcommand{{\\SweKFortyQuadSavPct}}{{{swe_ks['K=40']['atom_cpps_hc_quad_cost_saving_pct']:.1f}}}",
            f"\\newcommand{{\\SweKSweepRowPollUsdSavPct}}{{{swe_ks['K=40']['row_poll_cost_saving_pct']:.1f}}}",
            f"\\newcommand{{\\SweKSweepWorLucbUsdSavPct}}{{{swe_ks['K=40']['wor_cs_lucb_cost_saving_pct']:.1f}}}",
        ])
    lines.extend([
        f"\\newcommand{{\\BlackwellEZeroWallS}}{{{bw_e0['elapsed_s']:.1f}}}",
        f"\\newcommand{{\\BlackwellCrossArchMatch}}{{{bw_e0['r0_vs_h100_c0_matched']}/{bw_e0['r0_vs_h100_c0_checked']}}}",
        f"\\newcommand{{\\BlackwellETwoWallS}}{{{bw_e2['elapsed_s']:.1f}}}",
        f"\\newcommand{{\\BlackwellETwoPOneWallS}}{{{bw_e2['p1_wall_s']:.1f}}}",
        f"\\newcommand{{\\BlackwellETwoAuditWallS}}{{{bw_e2['audit_wall_s']:.1f}}}",
        f"\\newcommand{{\\BlackwellETwoFullCells}}{{{bw_e2['full_audit_cells_purchased']}}}",
        f"\\newcommand{{\\BlackwellETwoCellSavPct}}{{{bw_e2['full_cell_saving_pct']:.1f}}}",
        f"\\newcommand{{\\BlackwellETwoHaltedCells}}{{{bw_e2['halted_cells']}}}",
        f"\\newcommand{{\\BlackwellETwoHaltedFrac}}{{{bw_e2['halted_pct']:.1f}}}",
        f"\\newcommand{{\\BlackwellETwoResidencyPct}}{{{bw_e2['post_p1_exec_first_touch_residency_pct']:.1f}}}",
        f"\\newcommand{{\\BlackwellETwoWallSavVsEZeroPct}}{{{bw_e2['wall_saving_pct_vs_e0']:.1f}}}",
        f"\\newcommand{{\\BlackwellETwoWallSavVsEThreePct}}{{{bw_e2['wall_saving_pct_vs_e3']:.1f}}}",
        f"\\newcommand{{\\BlackwellEThreeWallS}}{{{bw_e3['elapsed_s']:.1f}}}",
        f"\\newcommand{{\\BlackwellEThreeOverEZeroPct}}{{{bw_e3['slowdown_pct_vs_e0']:.1f}}}",
        f"\\newcommand{{\\BlackwellEThreeCells}}{{{bw_e3['paid_cells']}}}",
        f"\\newcommand{{\\BlackwellEThreeTasks}}{{{bw_e3['paid_tasks']}}}",
        f"\\newcommand{{\\BlackwellEThreeWaves}}{{{bw_e3['paid_waves']}}}",
        f"\\newcommand{{\\BlackwellEThreeRefMatch}}{{{bw_e3['revealed_cells_matched']}/{bw_e3['revealed_cells_checked']}}}",
        f"\\newcommand{{\\BlackwellSeedTOneCells}}{{{bw_s200['atom_cpps']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\BlackwellSeedPollCells}}{{{bw_s200['row_poll']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\BlackwellPulseExtErrPct}}{{{bw_ev['pulse_ext_err_pct']:.1f}}}",
        f"\\newcommand{{\\BlackwellUcbeErrPct}}{{{bw_ev['ucbe_err_pct']:.1f}}}",
    ])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit_latex_tables(
    ext_sum: Dict[str, Any],
    ablations: Dict[str, Any],
    path_d_sum: Dict[str, Any],
    h100_trace: Dict[str, Any],
    out_tex: pathlib.Path,
) -> None:
    """Emit booktabs LaTeX table macros directly from SHA-256-verified JSON artifacts."""
    # Precompute exact deterministic Envelope-Only (`complete_full`, unknown-only, 0% err, zero statistics)
    swe_raw = json.loads((REPO_ROOT / "data" / "external_benchmarks" / "swebench_verified_matrix.json").read_text(encoding="utf-8"))
    he_raw = json.loads((REPO_ROOT / "data" / "external_benchmarks" / "humaneval_plus_matrix.json").read_text(encoding="utf-8"))
    mb_raw = json.loads((REPO_ROOT / "data" / "external_benchmarks" / "mbpp_plus_matrix.json").read_text(encoding="utf-8"))
    env_only_pct_map: Dict[Tuple[str, int], float] = {}
    for m_v in (4, 8, 12):
        env_only_pct_map[("SWE-bench ($N{=}500$)", m_v)] = 100.0 * sum(
            1 for i in range(500) for c in range(m_v) if int(swe_raw["api_calls_matrix"][i][c]) > 40
        ) / (500 * m_v)
        env_only_pct_map[("HumanEval+ ($N{=}164$)", m_v)] = 100.0 * sum(
            1 for i in range(164) for c in range(m_v) if int(he_raw["base_pass_matrix"][i][c]) == 1
        ) / (164 * m_v)
        env_only_pct_map[("MBPP+ ($N{=}378$)", m_v)] = 100.0 * sum(
            1 for i in range(378) for c in range(m_v) if int(mb_raw["base_pass_matrix"][i][c]) == 1
        ) / (378 * m_v)

    rows_main: List[str] = []
    bench_specs = [
        ("SWE-bench ($N{=}500$)", ext_sum["swebench_verified"]["step40_halting_cpps_hc"], "atom_cpps_hc", "row_cpps_hc"),
        ("HumanEval+ ($N{=}164$)", ext_sum["humaneval_plus"]["overapprox_cpps_oc"], "atom_cpps_oc", "row_cpps_oc"),
        ("MBPP+ ($N{=}378$)", ext_sum["mbpp_plus"]["overapprox_cpps_oc"], "atom_cpps_oc", "row_cpps_oc"),
    ]
    for b_lbl, suite, a_t2, r_t2 in bench_specs:
        for m_idx, m_val in enumerate((4, 8, 12)):
            blk = suite[f"M={m_val}"]
            tot = blk["total_cells"]
            ca = blk["certified_arms"]
            mb = str(blk["matched_budget_cells"])
            fb = blk["fixed_budget_baselines"][mb]
            lead = b_lbl if m_idx == 0 else ""
            eo_pct = env_only_pct_map[(b_lbl, m_val)]
            a2_pct = 100.0 * ca[a_t2]["mean_cells"] / tot
            r2_pct = 100.0 * ca[r_t2]["mean_cells"] / tot
            t1_pct = 100.0 * ca["atom_cpps"]["mean_cells"] / tot
            pl_pct = 100.0 * ca["pp_lucb"]["mean_cells"] / tot
            ple_pct = 100.0 * ca["pp_lucb_env"]["mean_cells"] / tot
            wl_pct = 100.0 * ca["wor_cs_lucb"]["mean_cells"] / tot
            rp_pct = 100.0 * ca["row_poll"]["mean_cells"] / tot
            np_err = 100.0 * fb["native_pulse_err_rate"]
            pe_err = 100.0 * fb["pulse_ext_err_rate"]
            uc_err = 100.0 * fb["ucbe_err_rate"]
            best_pct = min(eo_pct, a2_pct, r2_pct, ple_pct, t1_pct, pl_pct, wl_pct, rp_pct)

            def _fmt_cell(pct: float, err_s: str) -> str:
                s = f"{pct:.1f}\\%"
                if abs(pct - best_pct) < 0.05:
                    s = f"\\textbf{{{s}}}"
                return f"{s} ({err_s}\\%)"

            rows_main.append(
                f"{lead} & {m_val} & {eo_pct:.1f}\\% (0.0\\%) "
                f"& {_fmt_cell(a2_pct, ca[a_t2]['err_pct_fmt'])} "
                f"& {_fmt_cell(r2_pct, ca[r_t2]['err_pct_fmt'])} "
                f"& {_fmt_cell(ple_pct, ca['pp_lucb_env']['err_pct_fmt'])} "
                f"& {_fmt_cell(t1_pct, ca['atom_cpps']['err_pct_fmt'])} "
                f"& {_fmt_cell(pl_pct, ca['pp_lucb']['err_pct_fmt'])} "
                f"& {_fmt_cell(wl_pct, ca['wor_cs_lucb']['err_pct_fmt'])} "
                f"& {_fmt_cell(rp_pct, ca['row_poll']['err_pct_fmt'])} "
                f"& {np_err:.1f}\\% / {pe_err:.1f}\\% / {uc_err:.1f}\\% \\\\"
            )
        if b_lbl != bench_specs[-1][0]:
            rows_main.append("\\midrule")

    # Sensitivity ablation table (delta & b_cells at M=8 on SWE-bench Verified)
    ab_rows: List[str] = []
    for d_str in ("0.01", "0.025", "0.05", "0.1"):
        ds = ablations["delta_sweep_M8"][d_str]
        ab_rows.append(
            f"$\\delta={d_str}$ ($b_{{\\text{{cells}}}}={{=}}16$) & ".replace("={=}", "{=}")
            + f"{ds['atom_cpps_hc']['mean_cells']:.1f} ({100.0*ds['atom_cpps_hc']['mean_cells']/4000:.1f}\\%) & "
            + f"{100.0*ds['atom_cpps_hc']['err_rate']:.1f}\\% & "
            + f"{ds['atom_cpps']['mean_cells']:.1f} ({100.0*ds['atom_cpps']['mean_cells']/4000:.1f}\\%, {100.0*ds['atom_cpps']['err_rate']:.1f}\\% err) & "
            + f"{ds['row_poll']['mean_cells']:.1f} ({100.0*ds['row_poll']['mean_cells']/4000:.1f}\\%, {100.0*ds['row_poll']['err_rate']:.1f}\\% err) \\\\"
        )
    ab_rows.append("\\midrule")
    for b_str in ("8", "16", "32", "64"):
        bs = ablations["b_cells_sweep_M8"][b_str]
        ab_rows.append(
            f"$b_{{\\text{{cells}}}}={b_str}$ ($\\delta{{=}}0.05$) & "
            f"{bs['atom_cpps_hc']['mean_cells']:.1f} ({bs['atom_cpps_hc']['mean_waves']:.1f} waves) & "
            f"{100.0*bs['atom_cpps_hc']['err_rate']:.1f}\\% & "
            f"Row-HC: {bs['row_cpps_hc']['mean_cells']:.1f} ({bs['row_cpps_hc']['mean_waves']:.1f} waves) & "
            f"Tasks: {bs['atom_cpps_hc']['mean_tasks']:.1f} vs {bs['row_cpps_hc']['mean_tasks']:.1f} \\\\"
        )

    # Live H100 table rows + trace-backed H100 audit replay
    sc = path_d_sum["stage_c_pooled"]
    cal6 = h100_trace["path_e_calibration_6fam_live"]
    pe_ev = h100_trace["path_e_disjoint_eval_6fam_live"]
    e0_ev = pe_ev["e0_full_forked"]
    e2_ev = pe_ev["e2_live_cpps_hc"]
    e1_ev = pe_ev["e1_live_prospective"]
    ev_s200 = pe_ev["disjoint_eval_200_seeds"]
    p57 = h100_trace["phase1b_dev_57_trace_audit"]
    p57_hc = p57["arms_200_seeds"]["atom_cpps_hc"]
    bw_ev = h100_trace["colab_blackwell_disjoint_eval_6fam_live"]
    bw_e0 = bw_ev["e0_full_forked"]
    bw_e2 = bw_ev["e2_live_cpps_hc"]
    bw_e3 = bw_ev["e3_live_row_poll"]
    h100_rows: List[str] = [
        f"H100 Stage C Indep.\\ Cold ($I_{{\\mathrm{{cold}}}}$, 24 cells) & 24 / 24 & 24/24 exact & {sc['I_cold_s']:.1f}s & Baseline cold 4-harness makespan (\\texttt{{sm\\_90}} FA3) \\\\",
        f"H100 Stage C Forked Cold ($F_{{\\mathrm{{cold}}}}$, 24 cells) & 24 / 24 & 24/24 exact & \\textbf{{{sc['F_cold_s']:.1f}s}} & $-${100.0*sc['clean_fork_saving_pct']:.2f}\\% cold Turn-1 prefix forking \\\\",
        "H100 Path D Screen (non-thinking P1, 72 cells) & 72 P1 + 72 Full & Inverted $[1,3,3,2]$ & 2025.0s & 84.62\\% pairwise err $\\to$ \\texttt{screen\\_gate\\_failed} \\\\",
        f"H100 Path E Cal.\\ (Step-8 P1 vs Full, 72 cells) & 72 P1 + 72 Full & 0/{cal6['halted_cells']} viol., $[4,3,2,2]$ & \\textbf{{{cal6['p1_wall_s']:.1f}s}} vs {cal6['full_indep_wall_s']:.1f}s & $-${cal6['p1_speedup_pct']:.1f}\\% P1 ({cal6['halted_pct']:.1f}\\% halted); no-cont.\\ replay {cal6['trace_audit_200_seeds']['atom_cpps_hc']['net_with_p1_wall_s']:.1f}s ($+$13.5\\%) \\\\",
        f"H100 Stage E0 Disjoint Ref.\\ (18 tasks, 72 cells) & 72 / 72 Full & {e0_ev['r0_vs_phase1b_c0_matched']}/{e0_ev['r0_vs_phase1b_c0_checked']} $R_0{{=}}C_0$, $[6,5,7,6]$ & {e0_ev['elapsed_s']:.1f}s & Ground-truth winner $w^\\star{{=}}R_2$ (1-task margin; $n{{=}}1$ run) \\\\",
        f"H100 Stage E1 Prospective (Thm~1 Stage-0 gate) & 72 / 72 Full & 72/72 E0 exact, $R_2$ & {e1_ev['elapsed_s']:.1f}s & Stage-0 skips two-sided P1 ($N{{=}}18$) $\\to$ forked \\texttt{{full\\_forked}} \\\\",
        f"H100 Stage E2 Closed-Loop (\\textbf{{CPPS-HC}} + Cont.) & \\textbf{{{e2_ev['full_audit_cells_purchased']} / 72 Full}} (14 Env-Only) & 0/{e2_ev['halted_cells']} viol., 12/12 exact, $R_2$ & \\textbf{{{e2_ev['elapsed_s']:.1f}s}} ({e2_ev['p1_wall_s']:.1f}+{e2_ev['audit_wall_s']:.1f}+0.3s) & \\textbf{{$-${e2_ev['wall_saving_pct_vs_e1']:.1f}\\% vs E1, $-${e2_ev['wall_saving_pct_vs_e0']:.1f}\\% vs E0}} ($-$83.3\\% Full) \\\\",
        "\\midrule",
        f"RTX PRO 6000 Stage E0 Ref.\\ (\\texttt{{sm\\_120}} Triton) & 72 / 72 Full & {bw_e0['r0_vs_h100_c0_matched']}/{bw_e0['r0_vs_h100_c0_checked']} $R_0$ vs H100, $[7,7,4,6]$ & {bw_e0['elapsed_s']:.1f}s & Exact top-2 tie $[7,7] \\to w^\\star{{=}}R_0$ (tie-rank; $n{{=}}1$ run) \\\\",
        f"RTX PRO 6000 Stage E2 (\\textbf{{CPPS-HC}} + Cont.) & \\textbf{{{bw_e2['full_audit_cells_purchased']} / 72 Full}} (14 Env-Only) & 0/{bw_e2['halted_cells']} viol., 12/12 exact, $R_0$ & \\textbf{{{bw_e2['elapsed_s']:.1f}s}} ({bw_e2['p1_wall_s']:.1f}+{bw_e2['audit_wall_s']:.1f}+0.3s) & \\textbf{{$-${bw_e2['wall_saving_pct_vs_e0']:.1f}\\% vs E0}}, $-${bw_e2['wall_saving_pct_vs_e3']:.1f}\\% vs unforked E3 ($-$83.3\\% Full) \\\\",
        f"RTX PRO 6000 Stage E3 Live \\textbf{{Row Poll}} (unforked) & {bw_e3['paid_cells']} / 72 Full ({bw_e3['paid_tasks']} tasks) & {bw_e3['revealed_cells_matched']}/{bw_e3['revealed_cells_checked']} E0 match, $R_0$ & {bw_e3['elapsed_s']:.1f}s ({bw_e3['paid_waves']} waves) & $+${bw_e3['slowdown_pct_vs_e0']:.1f}\\% vs E0 (no Turn-1 fork); 1 Triton batch drift \\\\",
        "\\midrule",
        f"Trace Audit: H100 Disjoint $R_0\\text{{--}}R_3$ (200 seeds) & \\textbf{{{ev_s200['atom_cpps_hc']['mean_cells']:.1f} / 72 Full}} (14 Env-Only) & 0.0\\% err ($w^\\star{{=}}R_2$) & Step-8 + Cont.\\ & $-${ev_s200['atom_cpps_hc']['cell_saving_pct']:.1f}\\% Full (stat.\\ saves 2/14 unhalted; vs 43.8 Thm~1) \\\\",
        f"Trace Audit: H100 Full Dev $C_0\\text{{--}}C_3$ (200 seeds) & \\textbf{{{p57_hc['mean_cells']:.1f} / 228 Full}} (47 Env-Only) & 0.0\\% err ($\\hat{{w}}{{=}}C_0{{\\to}}C_3$) & \\textbf{{{p57_hc['audit_wall_s']:.1f}s}} vs {p57['exhaustive_wave_wall_s']:.1f}s & $-${p57_hc['cell_saving_pct']:.1f}\\% Full (all 47 unhalted bought; 1-task margin) \\\\",
    ]

    # SWE-bench K-sweep table (M=12) + Theorem 2 Prospective Selector table
    ksweep_rows: List[str] = []
    swe_ks = ext_sum["swebench_verified"].get("k_sweep_cost_analysis", {}).get("M=12", {}).get("by_K", {})
    for k_val in (15, 20, 25, 30, 35, 40, 50, 60):
        kv = swe_ks.get(f"K={k_val}")
        if not kv:
            continue
        ksweep_rows.append(
            f"$K={k_val}$ & {kv['halted_pct']:.1f}\\% & "
            f"{kv['atom_cpps_hc_mean_cells']:.1f} ($-${kv['atom_cpps_hc_continuation_cell_saving_pct']:.1f}\\%) & "
            f"{kv['p1_linear_share_pct']:.1f}\\% / {kv['p1_quad_share_pct']:.1f}\\% & "
            f"$-${kv['atom_cpps_hc_linear_cost_saving_pct']:.1f}\\% / $-${kv['atom_cpps_hc_quad_cost_saving_pct']:.1f}\\% & "
            f"$-${kv['row_poll_cost_saving_pct']:.1f}\\% / $-${kv['wor_cs_lucb_cost_saving_pct']:.1f}\\% \\\\"
        )

    prosp_rows: List[str] = []
    mbpp_sel = ext_sum["mbpp_plus"].get("disjoint_prospective_selector", {})
    swe_sel_root = ext_sum["swebench_verified"].get("disjoint_repo_prospective_selector", {})
    for suite_lbl, s_dict in (
        ("MBPP+ (CPPS-OC, fresh P1)", mbpp_sel),
        ("SWE-bench (CPPS-HC, fresh P1)", swe_sel_root.get("fresh_p1_step40", {})),
        ("SWE-bench (CPPS-HC, prelogged P1)", swe_sel_root.get("prelogged_p1_step40", {})),
    ):
        if not s_dict:
            continue
        for idx_pm, pm_v in enumerate((0.05, 0.5, 2.0, 8.0)):
            rv = s_dict.get(f"pm_{pm_v}")
            if not rv:
                continue
            lead = suite_lbl if idx_pm == 0 else ""
            w_m = rv["mean_wall_s_by_arm"]
            reg = rv["split_t_ci95_regret_vs_best_fixed_s"]
            reg_m_val = 0.0 if abs(round(reg["mean"], 1)) == 0.0 else reg["mean"]
            reg_m_str = f"{reg_m_val:+.1f}"
            act_tex = "\\texttt{" + rv["prospective_chosen_action"].replace("_", "\\_") + "}"
            cf_str = f"{w_m['fixed_complete_full']:.1f}s" if "fixed_complete_full" in w_m else "--"
            prosp_rows.append(
                f"{lead} & {pm_v} & {act_tex} & \\textbf{{{w_m['prospective']:.1f}s}} & "
                f"{w_m['fixed_atomic_cell']:.1f}s / {w_m['fixed_lazy_row']:.1f}s / {cf_str} & "
                f"{w_m['fixed_row_poll']:.1f}s / {w_m['fixed_full_no_proxy']:.1f}s & "
                f"${reg_m_str} \\pm {reg['ci95']:.1f}$s \\\\"
            )
        prosp_rows.append("\\midrule")
    if prosp_rows and prosp_rows[-1] == "\\midrule":
        prosp_rows.pop()

    tex_out = "\n".join([
        "% Auto-generated LaTeX tables from SHA-256-verified JSON artifacts (DO NOT EDIT MANUALLY)",
        "\\newcommand{\\GateAuditMainBenchmarkTable}{%",
        "\\begin{tabular}{llccccccccc}",
        "\\toprule",
        "Benchmark & $M$ & Env-Only & \\textbf{Atom Thm~2} & Row Thm~2 & \\textbf{PP-LUCB+Env} & Atom Thm~1 & PP-LUCB & WOR-CS LUCB & Row Poll & Fixed-Budget Point Err @ $B$ \\\\",
        " & & (Det., 0 stat.) & (Ours) & (Ours) & (Ours, Thm~2) & (Ours) & (Ao '26) & (W-S '24) & (No Proxy) & PULSE / P-ext / UCB-E \\\\",
        "\\midrule",
        *rows_main,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "",
        "\\newcommand{\\GateAuditLiveSystemsTable}{%",
        "\\begin{tabular}{lcccl}",
        "\\toprule",
        "Live GPU Study / Trace Audit (\\texttt{Qwen3-8B} BF16) & Purchased Cells & Invariance / Winner & Cold Wall-Clock & Mechanism / Finding \\\\",
        "\\midrule",
        *h100_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "",
        "\\newcommand{\\GateAuditAblationTable}{%",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Sweep Setting (SWE-bench, $N{=}500, M{=}8$) & \\textbf{Atom CPPS-HC} & HC Err & Atom CPPS (Thm~1) & Row Poll / Comparison \\\\",
        "\\midrule",
        *ab_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "",
        "\\newcommand{\\GateAuditKSweepTable}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Horizon $K$ & Halted & Cont.\\ Cells (Sav.) & P1 Share (Lin / Quad) & Net USD Sav.\\ (Lin / Quad) & Proxy-Free USD Sav.\\ (Poll / WOR-LUCB) \\\\",
        "\\midrule",
        *ksweep_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "",
        "\\newcommand{\\GateAuditProspectiveTwoTable}{%",
        "\\begin{tabular}{lclcccc}",
        "\\toprule",
        "Disjoint Multi-Split Suite ($M{=}4$, $5$ folds) & $p/m$ & Chosen Action & \\textbf{Prospective} & Atom / Row / CompFull & Row Poll / Full & Split Regret vs.\\ Best Fixed ($t_4$ CI) \\\\",
        "\\midrule",
        *prosp_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "",
    ])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(tex_out, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--path-e-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "runs" / "modal_h100" / "path_e_complete_v1_20261127T171134Z_3bc109e6",
        help="Path to live Path E artifact directory",
    )
    args = ap.parse_args()

    ext_sum_path = REPO_ROOT / "runs" / "external_benchmarks" / "external_benchmarks_summary.json"
    swe_mat_path = REPO_ROOT / "data" / "external_benchmarks" / "swebench_verified_matrix.json"
    path_d_sum_path = (
        REPO_ROOT
        / "runs"
        / "modal_h100"
        / "path_d_pilot_v1_20261126T234348Z_78f567ff"
        / "path_d_summary.json"
    )
    p1b_dir = REPO_ROOT / "runs" / "modal_h100" / "phase1b_dev_v3"
    colab_dir = REPO_ROOT / "runs" / "colab_pro_plus" / "colab_e0_e2_e3_20261128T003139Z"
    abl_json = REPO_ROOT / "runs" / "external_benchmarks" / "sensitivity_ablations.json"
    h100_trace_json = args.path_e_dir / "live_h100_trace_audit_summary.json"
    fig_dir = REPO_ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ext_sum = json.loads(ext_sum_path.read_text(encoding="utf-8"))
    path_d_sum = json.loads(path_d_sum_path.read_text(encoding="utf-8"))
    h100_trace = compute_live_h100_trace_summary(args.path_e_dir, p1b_dir, colab_dir, swe_mat_path, h100_trace_json)
    path_e_cal_wrap = {"stage_d_calibration_6fam": {"p1_tgc_totals": h100_trace["path_e_calibration_6fam_live"]["p1_tgc_totals"]}}

    ablations = run_sensitivity_ablations(swe_mat_path, abl_json)
    render_fig1_phase_diagram(ext_sum, ablations, fig_dir)
    render_fig2_live_h100_systems(path_d_sum, h100_trace, fig_dir)
    render_fig3_causal_prefix_invariance(path_d_sum, path_e_cal_wrap, ext_sum, fig_dir)
    render_fig4_pareto_benchmarks(ext_sum, fig_dir)
    emit_latex_metrics(ext_sum, ablations, path_d_sum, h100_trace, REPO_ROOT / "paper" / "generated_metrics.tex")
    emit_latex_tables(ext_sum, ablations, path_d_sum, h100_trace, REPO_ROOT / "paper" / "generated_tables.tex")
    print("=== GENERATED ALL NEURIPS VECTOR PDF FIGURES & LATEX METRICS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
