#!/usr/bin/env python3
"""
Generate ALL publication-grade vector PDF figures (fig1..fig4), exact LaTeX metric macros
(`paper/generated_metrics.tex`), and exact LaTeX tables (`paper/generated_tables.tex`)
for the ICML 2027 8-page two-column GateAudit manuscript directly from verified JSON receipts.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Colorblind-safe Okabe-Ito palette
C_UNIFIED = "#0072B2"    # Deep Blue (GateAudit-Unified)
C_MIX     = "#009E73"    # Bluish Green (Atom CPPS-Mix)
C_FIX     = "#56B4E9"    # Sky Blue (Atom CPPS fixed eta)
C_WCE     = "#CC79A7"    # Reddish Purple (WOR-CS+Env)
C_ENVONLY = "#333333"    # Charcoal (Env-Only deterministic)
C_WORCS   = "#7F7F7F"    # Gray (WOR-CS no proxy)
C_NP      = "#D55E00"    # Vermilion (Native PULSE CI-stop)
C_NPENV   = "#E69F00"    # Orange (Native PULSE CI-stop+Env)
C_SH      = "#882255"    # Wine (Sequential Halving)


def render_fig1_architecture(fig_dir: pathlib.Path) -> None:
    """
    Clean two-column vector schematic (no figure title inside graphic per ICML guidelines):
    End-to-end GateAudit system & exact-rational audit pipeline.
    """
    fig, ax = plt.subplots(figsize=(6.85, 2.22))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111", lw=1.1):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.30,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.35, title, ha="center", va="top",
                fontsize=6.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 3.6) / 2 + 0.25, body, ha="center", va="center",
                fontsize=5.65, color="#222222", linespacing=1.22)

    def arrow(x1, y1, x2, y2, label="", color="#333333", rad=0.0, lx=0.0, ly=0.0, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=3.8,head_width=2.1",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=1.0, linestyle=ls,
        )
        ax.add_patch(arr)
        if label:
            mx, my = 0.5 * (x1 + x2) + lx, 0.5 * (y1 + y2) + ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=5.5,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))

    # Column 1: Inputs + Optional Spot-Check
    box(0.6, 20.5, 16.4, 15.2, "1. Inputs & Router",
        "$M$ agent harnesses\n$N$ tasks, risk $\\delta$\nStage-0 Cost Model:\ncheck proxy/full ratio",
        "#F4F6F9", "#5C6B7A")
    box(0.6, 1.8, 16.4, 14.0, "Envelope Spot-Check",
        "Draw $K_{\\mathrm{spot}}$ $\\mathcal{K}_0$ cells WOR;\nbounds violation count $V$;\nfail-closed to full/WOR-CS\non any violation",
        "#FFF8EB", "#C97A00", title_color="#8C4F00")

    # Column 2: Causal F_0 Envelope + GPU Prefix Continuation
    box(20.6, 20.0, 19.6, 15.7, "2. Causal $F_0$ Envelope",
        "Thm 2(a) Step-$K$ Halting:\nhalted $\\Rightarrow s^*_{ic} = \\hat{s}_{ic}$\nThm 2(b) Subset Tests:\nfail base $\\Rightarrow s^*_{ic} = 0$\nPre-seeds $\\mathcal{K}_0$ (0 err)",
        "#EBF5FB", "#0072B2", title_color="#005282")
    box(20.6, 1.8, 19.6, 13.5, "GPU Prefix Continuation",
        "Prefix-forked SGLang\nRadixCache reuse:\nresume unhalted cells\nfrom Step $K+1$",
        "#EAF7F2", "#009E73", title_color="#006B4E")

    # Column 3: GateAudit-Unified (Phase A + Phase B)
    outer = FancyBboxPatch(
        (45.2, 1.3), 33.4, 35.4,
        boxstyle="round,pad=0.35,rounding_size=1.3",
        facecolor="#F8FAFD", edgecolor="#0072B2", linewidth=1.25, linestyle="--",
    )
    ax.add_patch(outer)
    ax.text(61.9, 35.8, "3. GateAudit-Unified (Thm 3: $\\delta = \\delta_1 + \\delta_2$)",
            ha="center", va="top", fontsize=6.7, fontweight="bold", color="#005282")

    box(46.7, 20.0, 30.4, 12.6, "Phase A: Mixture CPPS ($\\delta_1 = 4\\delta/5$)",
        "4-pt rational mix $\\mathcal{M}_s^{\\mathrm{mix}} = \\frac{1}{4}\\Sigma_{\\eta}\\mathcal{M}_s^{(\\eta)}$\n"
        "Anchored at $\\hat{w}$; threshold $1/\\delta_1$ (no $M$ union)\n"
        "$\\mathcal{F}_s$ suspect pause ($\\mathcal{M}^{\\mathrm{mix}} \\leq 1/4$)",
        "#FFFFFF", "#0072B2", title_color="#005282", lw=0.95)

    box(46.7, 2.5, 30.4, 12.2, "Phase B: Survivor Re-Anchor ($\\delta_2 = \\delta/5$)",
        "Triggered whenever $|\\mathcal{S}_\\tau| \\geq 2$\n"
        "Fresh WOR draws over remaining $\\mathcal{U}_c^{(\\tau)}$;\n"
        "exact-rational WOR-CS at level $\\delta_2/|\\mathcal{S}_\\tau|$",
        "#FDF4F8", "#A33E76", title_color="#7A2455", lw=0.95)

    # Column 4: Risk-Limited Output
    box(83.8, 10.2, 15.8, 17.5, "4. Audit Output",
        "Exact Fraction\nwinner $\\tilde{w}$:\n$P(\\tilde{w} \\neq w^*) \\leq \\delta$\nSHA-256 ledger &\n$\\delta$-faithful rollout",
        "#EDF7ED", "#2E7D32", title_color="#1B5E20", lw=1.2)

    # Arrows placed cleanly in column gaps
    arrow(17.3, 28.0, 20.3, 28.0)
    arrow(17.3, 8.8, 20.3, 8.8, color="#C97A00", ls="--")
    arrow(30.4, 19.7, 30.4, 15.6, color="#009E73")
    arrow(40.5, 26.8, 46.4, 26.8, label="$\\mathcal{K}_0$", color="#0072B2", ly=1.8)
    arrow(40.5, 8.6, 46.4, 8.6, label="oracle", color="#009E73", ly=1.8)
    arrow(61.9, 19.7, 61.9, 15.0, label="if $\\mathcal{S}_\\tau \\neq \\{\\hat{w}\\}$", color="#A33E76", lx=7.5)
    arrow(77.4, 26.2, 83.5, 21.8, label="clean", color="#0072B2", lx=0.2, ly=2.3)
    arrow(77.4, 8.8, 83.5, 15.2, label="re-anchor", color="#A33E76", lx=0.8, ly=-2.5)

    fig.savefig(fig_dir / "fig1_architecture.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def render_fig2_m40_and_phase(
    tier1: Dict[str, Any], patch: Dict[str, Any], ext_sum: Dict[str, Any], fig_dir: pathlib.Path
) -> None:
    """
    2-panel Figure 2:
      (a) Real SWE-bench Verified (N=500, 40 mini-swe-agent runs) M-scaling across BOTH
          Clean (non-inverted) and Frontier (proxy-inverted) rosters, showing multiplicity-free
          CPPS-mix & GateAudit-Unified vs WOR-CS+Env, Env-Only, CPPS-fix, and WOR-CS.
      (b) Modeled Unit Phase Diagram (Prop. 2 p/m crossover) + SWE-bench USD vs. Cell regime.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.12), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28})

    # Panel A: Clean M=4..30 AND Frontier M=4..40 (expressed as % of NM full cells!)
    cl = tier1["swe_m40_clean_scaling"]
    fr = tier1["swe_m40_frontier_scaling"]
    ms_cl = [4, 8, 12, 20, 30]
    ms_fr = [4, 8, 12, 20, 30, 40]

    def _pct(block, ms, key):
        return [100.0 * block[f"M={m}"]["arms"][key]["mean_cells"] / (500.0 * m) for m in ms]

    def _env_pct(block, ms):
        return [100.0 * block[f"M={m}"]["env_only"]["env_only_det_seq_mean_cells"] / (500.0 * m) for m in ms]

    # Solid lines: Clean non-inverted roster (M=4..30); Dashed: Proxy-inverted Frontier (M=4..40)
    ax1.plot(ms_cl, _pct(cl, ms_cl, "atom_cpps_env_mix"), "-o", ms=4.2, lw=1.8, color=C_MIX, label="CPPS-Mix (Clean)")
    ax1.plot(ms_cl, _pct(cl, ms_cl, "gateaudit_unified"), "-s", ms=4.0, lw=1.8, color=C_UNIFIED, label="GateAudit-Unified (Clean)")
    ax1.plot(ms_cl, _pct(cl, ms_cl, "pp_lucb_env"), "-^", ms=4.0, lw=1.5, color=C_WCE, label="WOR-CS+Env (Clean)")
    ax1.plot(ms_cl, _env_pct(cl, ms_cl), ":x", ms=4.5, lw=1.3, color=C_ENVONLY, label="Env-Only Det. (Clean)")

    ax1.plot(ms_fr, _pct(fr, ms_fr, "gateaudit_unified"), "--s", ms=3.8, lw=1.6, color=C_UNIFIED, alpha=0.85, label="Unified (Inverted)")
    ax1.plot(ms_fr, _pct(fr, ms_fr, "atom_cpps_env_fixed"), "--d", ms=3.5, lw=1.2, color=C_FIX, label="CPPS-Fix (Inverted)")
    ax1.plot(ms_fr, _pct(fr, ms_fr, "wor_cs_lucb"), "-.", lw=1.3, color=C_WORCS, label="WOR-CS (No Proxy)")

    ax1.set_xticks([4, 8, 12, 20, 30, 40])
    ax1.set_xlabel("Candidate Roster Size $M$ (Real SWE-bench Runs)")
    ax1.set_ylabel("Paid Oracle Cells (% of $NM$)")
    ax1.set_ylim(8, 108)
    ax1.legend(loc="upper right", ncol=2, fontsize=5.7, frameon=True, framealpha=0.94, handlelength=1.7, columnspacing=0.7)
    ax1.annotate("Clean $M{=}30$:\nCPPS-Mix $-15.8\\%$\nvs. WOR-CS+Env",
                 xy=(30, 14.6), xytext=(19.0, 39.5),
                 fontsize=5.8, color="#006B4E", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#009E73", lw=0.6, alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color="#006B4E", lw=0.95, connectionstyle="arc3,rad=-0.12"))

    # Panel B: Modeled Unit Phase Diagram (Prop. 2 crossover)
    swe_m8 = ext_sum["swebench_verified"]["step40_halting_cpps_hc"]["M=8"]["certified_arms"]
    r_c, r_t, r_w = swe_m8["row_cpps"]["mean_cells"], swe_m8["row_cpps"]["mean_tasks"], swe_m8["row_cpps"]["mean_waves"]
    a_c, a_t, a_w = swe_m8["atom_cpps"]["mean_cells"], swe_m8["atom_cpps"]["mean_tasks"], swe_m8["atom_cpps"]["mean_waves"]
    ah_c, ah_t, ah_w = swe_m8["atom_cpps_hc"]["mean_cells"], swe_m8["atom_cpps_hc"]["mean_tasks"], swe_m8["atom_cpps_hc"]["mean_waves"]
    rh_c, rh_t, rh_w = swe_m8["row_cpps_hc"]["mean_cells"], swe_m8["row_cpps_hc"]["mean_tasks"], swe_m8["row_cpps_hc"]["mean_waves"]

    pm_grid = np.logspace(-1.5, 1.75, 140)
    qm = 0.025
    full_fork = pm_grid * 500.0 + 0.82 * 4000.0 + qm * 250.0
    c_atom_t1 = (pm_grid * a_t + a_c + qm * a_w) / full_fork
    c_row_t1 = (pm_grid * r_t + r_c + qm * r_w) / full_fork
    c_atom_hc = (pm_grid * ah_t + ah_c + qm * ah_w) / full_fork
    c_row_hc = (pm_grid * rh_t + rh_c + qm * rh_w) / full_fork

    ax2.semilogx(pm_grid, 100.0 * c_atom_t1, "--", lw=1.3, color=C_FIX, label="Atom CPPS (Thm 1)")
    ax2.semilogx(pm_grid, 100.0 * c_row_t1, "--", lw=1.3, color=C_MIX, label="Row CPPS (Thm 1)")
    ax2.semilogx(pm_grid, 100.0 * c_atom_hc, "-", lw=1.8, color=C_UNIFIED, label="Atom CPPS-HC (Thm 2)")
    ax2.semilogx(pm_grid, 100.0 * c_row_hc, "-.", lw=1.5, color="#005A40", label="Row CPPS-HC (Thm 2)")
    ax2.axhline(100.0, color="#666666", linestyle=":", lw=0.9)

    if a_t > r_t:
        pm_star = (r_c - a_c + qm * (r_w - a_w)) / (a_t - r_t)
        ax2.axvline(pm_star, color="#444444", linestyle=":", lw=1.0)
        ax2.text(pm_star * 0.82, 56, f"$(p/m)^*={pm_star:.1f}$", ha="right", fontsize=6.1, color="#333333",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    ax2.axvspan(0.03, 0.12, color="#E8F4F8", alpha=0.55)
    ax2.text(0.034, 121, "EvalPlus", fontsize=6.2, color="#005073", fontweight="bold")
    ax2.axvspan(0.35, 1.8, color="#FFF3E0", alpha=0.45)
    ax2.text(0.42, 121, "SWE", fontsize=6.2, color="#8C4A00", fontweight="bold")
    ax2.axvspan(3.0, 18.0, color="#E8F5E9", alpha=0.45)
    ax2.text(3.5, 121, "AppWorld", fontsize=6.2, color="#1B5E20", fontweight="bold")

    ax2.set_xlabel("Task Setup-to-Rollout Ratio $p / m$ (log)")
    ax2.set_ylabel("Modeled Cost (% of Forked Full)")
    ax2.set_ylim(0, 132)
    ax2.legend(loc="lower right", fontsize=6.0, frameon=True, framealpha=0.92)

    fig.savefig(fig_dir / "fig2_m40_and_phase.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def render_fig3_live_gpu(live_data: Dict[str, Any], fig_dir: pathlib.Path) -> None:
    """
    2-panel Figure 3: Live GPU AppWorld Multi-Hardware / Multi-Model / Multi-M Wall-Clock Results.
      (a) Cold wall-clock time (s) comparing Full Forked (E0) vs GateAudit (E2 = Step-8 P1 + Continuation)
          across Modal H100 (Qwen3 M=4), Colab G4 Blackwell (Qwen3 M=4), Colab A100 (Qwen3 M=4 n=3 mean±SD,
          Qwen3 M=8 144 cells, and 2nd model family Llama-3.1).
      (b) Normalized wall-clock time (% of E0) & continuation cell fraction (% of NM) across all live configs.
    """
    entries = live_data["entries"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.02), gridspec_kw={"width_ratios": [1.08, 1.05], "wspace": 0.28})

    labels = [e["short_label"] for e in entries]
    x = np.arange(len(entries))
    w = 0.34

    e0_s = [e["e0_s"] for e in entries]
    e0_sd = [e.get("e0_sd", 0.0) for e in entries]
    p1_s = [e["p1_s"] for e in entries]
    aud_s = [e["audit_s"] for e in entries]
    e2_sd = [e.get("e2_sd", 0.0) for e in entries]

    has_err_e0 = any(sd > 0 for sd in e0_sd)
    has_err_e2 = any(sd > 0 for sd in e2_sd)
    ax1.bar(x - w / 2, e0_s, w, yerr=(e0_sd if has_err_e0 else None), capsize=(2.5 if has_err_e0 else 0),
            color="#B0BEC5", edgecolor="#455A64", lw=0.7, label="Full Forked (E0)")
    ax1.bar(x + w / 2, p1_s, w, color=C_UNIFIED, edgecolor="#004C77", lw=0.7, label="GateAudit Step-8 P1")
    ax1.bar(x + w / 2, aud_s, w, bottom=p1_s, yerr=(e2_sd if has_err_e2 else None), capsize=(2.5 if has_err_e2 else 0),
            color=C_MIX, edgecolor="#006B4E", lw=0.7, label="Step-8 Continuation")

    for i, e in enumerate(entries):
        tot_e2 = e["e2_s"]
        sav = e["wall_saving_pct"]
        ax1.text(x[i] + w / 2, tot_e2 + max(e0_s) * 0.025 + e2_sd[i], f"-{sav:.0f}%",
                 ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#005282",
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=5.6)
    ax1.set_ylabel("Cold Wall-Clock Time (s)")
    ax1.set_ylim(0, max(e0_s) * 1.24)
    ax1.legend(loc="upper left", fontsize=5.8, frameon=True, framealpha=0.94)

    # Panel B: Wall-Clock Cost (% of E0) vs Continuation Cells Paid (% of NM)
    wall_pct = [100.0 * e["e2_s"] / e["e0_s"] for e in entries]
    cell_pct = [100.0 * e["cont_cells"] / e["total_cells"] for e in entries]
    ax2.bar(x - w / 2, wall_pct, w, color=C_UNIFIED, alpha=0.88, label="End-to-End Wall (% E0)")
    ax2.bar(x + w / 2, cell_pct, w, color=C_NPENV, alpha=0.90, label="Cont. Cells (% $NM$)")
    ax2.axhline(100.0, color="#666666", linestyle=":", lw=0.9)
    for i in range(len(entries)):
        ax2.text(x[i] - w / 2, wall_pct[i] + 2.0, f"{wall_pct[i]:.0f}%", ha="center", va="bottom", fontsize=5.5, color="#004C77", fontweight="bold")
        ax2.text(x[i] + w / 2, cell_pct[i] + 2.0, f"{cell_pct[i]:.0f}%", ha="center", va="bottom", fontsize=5.5, color="#8C4F00")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=5.6)
    ax2.set_ylabel("Share of Full Reference (%)")
    ax2.set_ylim(0, 128)
    ax2.legend(loc="upper center", ncol=2, fontsize=5.8, frameon=True, framealpha=0.94, columnspacing=0.8)

    fig.savefig(fig_dir / "fig3_live_gpu.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def render_fig4_frontier_and_spotcheck(patch: Dict[str, Any], tier1: Dict[str, Any], fig_dir: pathlib.Path) -> None:
    """
    2-panel Figure 4:
      (a) Apples-to-apples +Env Risk-Cost Comparison across SWE-bench M=12, HumanEval+ M=12, MBPP+ M=12:
          GateAudit-Unified vs WOR-CS+Env vs Native PULSE CI-stop+Env vs PULSE-ext CI-stop+Env vs Env-Only.
      (b) Certified Envelope Spot-Check (K_spot in {0, 50, 100, 150}) under silent flakiness eps in {0..2%}
          on SWE-bench M=4 (200 seeds), pulling silent error from 31.5% down to 0.0%!
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.08), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28})

    # Panel A: Grouped bar chart of % NM paid cells at M=12 (all receiving identical F_0 envelope!)
    bms = [
        ("SWE-bench\n($M{=}12$)", patch["fair_table2_with_env_baselines"]["swebench_step40"]["M=12"]),
        ("HumanEval+\n($M{=}12$)", patch["fair_table2_with_env_baselines"]["humaneval_plus"]["M=12"]),
        ("MBPP+\n($M{=}12$)", patch["fair_table2_with_env_baselines"]["mbpp_plus"]["M=12"]),
    ]
    x = np.arange(len(bms))
    bw = 0.15
    series = [
        ("GateAudit-Unified", "unified", C_UNIFIED),
        ("WOR-CS+Env", "wor_cs_env", C_WCE),
        ("Env-Only (Det.)", "__env_only__", C_ENVONLY),
        ("PULSE-ext CI+Env", "pe_ci_bonf_env", C_NPENV),
        ("Native PULSE CI+Env", "np_ci_bonf_env", C_NP),
    ]
    for s_idx, (lbl, key, col) in enumerate(series):
        vals = []
        for _, blk in bms:
            if key == "__env_only__":
                vals.append(100.0 * blk["env_only"]["env_only_det_seq_mean_cells"] / blk["total_cells"])
            else:
                vals.append(blk["arms"][key]["cell_pct_of_full"])
        offset = (s_idx - 2.0) * bw
        ax1.bar(x + offset, vals, bw * 0.92, color=col, label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in bms], fontsize=7.0)
    ax1.set_ylabel("Paid Oracle Cells (% of $NM$)")
    ax1.set_ylim(0, 84)
    ax1.legend(loc="upper center", fontsize=5.6, ncol=2, frameon=True, framealpha=0.94, columnspacing=0.8)

    # Panel B: Certified Envelope Spot-Check across eps in {0%, 0.5%, 1%, 2%} on SWE-bench M=4
    eps_vals = [0.0, 0.5, 1.0, 2.0]
    eps_keys = ["eps=0.0", "eps=0.005", "eps=0.01", "eps=0.02"]
    unverified = [100.0 * tier1["flaky_stress_test"]["swebench_under_halting"][k]["directional_unified_err_rate"] for k in eps_keys]
    k50 = [100.0 * patch["certified_envelope_spotcheck"]["K_spot=50"][k]["err_rate"] for k in eps_keys]
    k100 = [100.0 * patch["certified_envelope_spotcheck"]["K_spot=100"][k]["err_rate"] for k in eps_keys]
    k150 = [100.0 * patch["certified_envelope_spotcheck"]["K_spot=150"][k]["err_rate"] for k in eps_keys]

    ax2.plot(eps_vals, unverified, "-o", lw=1.8, ms=4.5, color=C_NP, label="Unverified Env. ($K_{\\mathrm{spot}}{=}0$)")
    ax2.plot(eps_vals, k50, "--s", lw=1.4, ms=4.0, color=C_NPENV, label="Spot-Check $K_{\\mathrm{spot}}{=}50$")
    ax2.plot(eps_vals, k100, "-.^", lw=1.4, ms=4.0, color=C_WCE, label="Spot-Check $K_{\\mathrm{spot}}{=}100$")
    ax2.plot(eps_vals, k150, "-D", lw=1.9, ms=4.3, color=C_UNIFIED, label="Spot-Check $K_{\\mathrm{spot}}{=}150$")
    ax2.axhline(5.0, color="#222222", linestyle=":", lw=1.1, label="Target Risk $\\delta = 5\\%$")
    ax2.annotate("94% detected\n$\\Rightarrow$ 0.0% err", xy=(2.0, 0.3), xytext=(1.22, 13.5),
                 fontsize=5.9, color="#005282", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_UNIFIED, lw=0.6, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=C_UNIFIED, lw=0.9))
    ax2.set_xticks(eps_vals)
    ax2.set_xticklabels(["0%", "0.5%", "1.0%", "2.0%"])
    ax2.set_xlabel("Silent Violation Rate $\\epsilon$ on $\\mathcal{K}_0$")
    ax2.set_ylabel("Empirical Wrong-Winner Rate (%)")
    ax2.set_ylim(-1.0, 35.0)
    ax2.legend(loc="upper left", fontsize=6.0, frameon=True, framealpha=0.92)

    fig.savefig(fig_dir / "fig4_frontier_and_spotcheck.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def collect_live_gpu_data() -> Dict[str, Any]:
    """Assemble all verified live GPU receipts (Modal H100, Colab G4 Blackwell, Colab A100 Tier-2)."""
    entries: List[Dict[str, Any]] = []

    # 1. Modal H100 SXM5 (sm_90): Qwen3-8B, M=4 (72 cells)
    h100_e0 = json.loads((REPO_ROOT / "runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_e_arm_full_forked.json").read_text())
    h100_e2 = json.loads((REPO_ROOT / "runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_e_arm_cpps_hc.json").read_text())
    h100_e0_s = h100_e0["controller_wall_ms"] / 1000.0
    h100_e2_s = h100_e2["controller_wall_ms"] / 1000.0
    entries.append({
        "id": "modal_h100_qwen3_m4",
        "short_label": "H100\nQ3 ($M{=}4$)",
        "hardware": "Modal H100 SXM5 (\\texttt{sm\\_90})",
        "model": "Qwen3-8B",
        "M": 4, "N": 18, "total_cells": 72, "n_reps": 1,
        "e0_s": round(h100_e0_s, 1), "e0_sd": 0.0,
        "e2_s": round(h100_e2_s, 1), "e2_sd": 0.0,
        "p1_s": round(h100_e2["p1_wall_ms"] / 1000.0, 1),
        "audit_s": round(h100_e2["audit_wall_ms"] / 1000.0, 1),
        "wall_saving_pct": round(100.0 * (1.0 - h100_e2_s / h100_e0_s), 1),
        "speedup_x": round(h100_e0_s / h100_e2_s, 2),
        "cont_cells": int(h100_e2["full_audit_cells_purchased"]),
        "halted_cells": int(h100_e2["halted_cells_total"]),
        "halting_mismatches": int(h100_e2["halting_outcome_mismatches"]),
        "winner_match": bool(h100_e2["exact_winner_match_vs_separate_reference"]),
        "stat_elim": bool(h100_e2.get("early_certificate", False)),
        "full_totals": h100_e0["full_tgc_totals"],
    })

    # 2. Colab Pro+ G4 RTX PRO 6000 Blackwell (sm_120): Qwen3-8B, M=4 (72 cells)
    g4_e0 = json.loads((REPO_ROOT / "runs/colab_pro_plus/colab_e0_e2_e3_20261128T003139Z/stage_e_arm_full_forked.json").read_text())
    g4_e2 = json.loads((REPO_ROOT / "runs/colab_pro_plus/colab_e0_e2_e3_20261128T003139Z/stage_e_arm_cpps_hc.json").read_text())
    g4_e0_s = g4_e0["controller_wall_ms"] / 1000.0
    g4_e2_s = g4_e2["controller_wall_ms"] / 1000.0
    entries.append({
        "id": "colab_g4_qwen3_m4",
        "short_label": "Blackwell\nQ3 ($M{=}4$)",
        "hardware": "Colab RTX PRO 6000 (\\texttt{sm\\_120})",
        "model": "Qwen3-8B",
        "M": 4, "N": 18, "total_cells": 72, "n_reps": 1,
        "e0_s": round(g4_e0_s, 1), "e0_sd": 0.0,
        "e2_s": round(g4_e2_s, 1), "e2_sd": 0.0,
        "p1_s": round(g4_e2["p1_wall_ms"] / 1000.0, 1),
        "audit_s": round(g4_e2["audit_wall_ms"] / 1000.0, 1),
        "wall_saving_pct": round(100.0 * (1.0 - g4_e2_s / g4_e0_s), 1),
        "speedup_x": round(g4_e0_s / g4_e2_s, 2),
        "cont_cells": int(g4_e2["full_audit_cells_purchased"]),
        "halted_cells": int(g4_e2["halted_cells_total"]),
        "halting_mismatches": int(g4_e2["halting_outcome_mismatches"]),
        "winner_match": bool(g4_e2["exact_winner_match_vs_separate_reference"]),
        "stat_elim": bool(g4_e2.get("early_certificate", False)),
        "full_totals": g4_e0["full_tgc_totals"],
    })

    t2_root = REPO_ROOT / "runs/colab_pro_plus/tier2_a100_20261128"
    # 3. Colab A100: T2-A Qwen3-8B M=4 n=3 cold replicates (if completed)
    t2a_p = t2_root / "t2a/t2a_aggregate.json"
    if t2a_p.is_file():
        t2a = json.loads(t2a_p.read_text())
        rep0 = t2a["replicates"][0]
        entries.append({
            "id": "colab_a100_qwen3_m4_n3",
            "short_label": f"A100 ($n{{=}}{t2a['n_repeats']}$)\nQwen3 $M{{=}}4$",
            "hardware": f"Colab A100-40GB (\\texttt{{sm\\_80}}, $n{{=}}{t2a['n_repeats']}$)",
            "model": "Qwen3-8B",
            "M": 4, "N": 18, "total_cells": 72, "n_reps": t2a["n_repeats"],
            "e0_s": t2a["e0_mean_s"], "e0_sd": t2a["e0_sd_s"],
            "e2_s": t2a["e2_mean_s"], "e2_sd": t2a["e2_sd_s"],
            "p1_s": t2a["p1_mean_s"], "audit_s": t2a["audit_mean_s"],
            "wall_saving_pct": t2a["saving_pct_mean"],
            "wall_saving_sd": t2a["saving_pct_sd"],
            "speedup_x": round(t2a["speedup_mean_x"], 2),
            "cont_cells": int(rep0["e2_gateaudit"]["continuation_cells_purchased"]),
            "halted_cells": int(rep0["e2_gateaudit"]["halted_cells_total"]),
            "halting_mismatches": sum(int(r["e2_gateaudit"]["halting_outcome_mismatches"]) for r in t2a["replicates"]),
            "winner_match": all(bool(r["e2_gateaudit"]["exact_winner_match"]) for r in t2a["replicates"]),
            "stat_elim": bool(rep0["e2_gateaudit"]["relies_on_statistical_elimination"]),
            "det_identical": bool(t2a["deterministic_matrix_identical_across_reps"]),
            "full_totals": rep0["e0_full_forked"]["full_tgc_totals"],
        })

    # 4. Colab A100: T2-C Qwen3-8B M=8 (144 cells, if completed)
    t2c_p = t2_root / "t2c/t2c_qwen3_m8_summary.json"
    if t2c_p.is_file():
        t2c = json.loads(t2c_p.read_text())
        entries.append({
            "id": "colab_a100_qwen3_m8",
            "short_label": "A100\nQ3 ($M{=}8$)",
            "hardware": "Colab A100-40GB (\\texttt{sm\\_80})",
            "model": "Qwen3-8B ($M{=}8$)",
            "M": 8, "N": 18, "total_cells": 144, "n_reps": 1,
            "e0_s": t2c["e0_full_forked"]["controller_wall_s"], "e0_sd": 0.0,
            "e2_s": t2c["e2_gateaudit"]["controller_wall_s"], "e2_sd": 0.0,
            "p1_s": t2c["e2_gateaudit"]["p1_wall_s"],
            "audit_s": t2c["e2_gateaudit"]["audit_wall_s"],
            "wall_saving_pct": t2c["comparison"]["wall_clock_saving_pct"],
            "speedup_x": round(t2c["comparison"]["wall_clock_speedup_x"], 2),
            "cont_cells": int(t2c["e2_gateaudit"]["continuation_cells_purchased"]),
            "halted_cells": int(t2c["e2_gateaudit"]["halted_cells_total"]),
            "halting_mismatches": int(t2c["e2_gateaudit"]["halting_outcome_mismatches"]),
            "winner_match": bool(t2c["e2_gateaudit"]["exact_winner_match"]),
            "stat_elim": bool(t2c["e2_gateaudit"]["relies_on_statistical_elimination"]),
            "full_totals": t2c["e0_full_forked"]["full_tgc_totals"],
        })

    # 5. Colab A100: 2nd model family Nemotron-Nano-8B (Llama-3.1, if completed)
    t2n_p = t2_root / "t2b_nemotron/t2b_nemotron_llama8b_summary.json"
    if t2n_p.is_file():
        t2n = json.loads(t2n_p.read_text())
        entries.append({
            "id": "colab_a100_nemotron_m4",
            "short_label": "A100\nNemo-8B",
            "hardware": "Colab A100-40GB (\\texttt{sm\\_80})",
            "model": "Llama-3.1-Nemotron-Nano-8B",
            "M": 4, "N": 18, "total_cells": 72, "n_reps": 1,
            "e0_s": t2n["e0_full_forked"]["controller_wall_s"], "e0_sd": 0.0,
            "e2_s": t2n["e2_gateaudit"]["controller_wall_s"], "e2_sd": 0.0,
            "p1_s": t2n["e2_gateaudit"]["p1_wall_s"],
            "audit_s": t2n["e2_gateaudit"]["audit_wall_s"],
            "wall_saving_pct": t2n["comparison"]["wall_clock_saving_pct"],
            "speedup_x": round(t2n["comparison"]["wall_clock_speedup_x"], 2),
            "cont_cells": int(t2n["e2_gateaudit"]["continuation_cells_purchased"]),
            "halted_cells": int(t2n["e2_gateaudit"]["halted_cells_total"]),
            "halting_mismatches": int(t2n["e2_gateaudit"]["halting_outcome_mismatches"]),
            "winner_match": bool(t2n["e2_gateaudit"]["exact_winner_match"]),
            "stat_elim": bool(t2n["e2_gateaudit"]["relies_on_statistical_elimination"]),
            "full_totals": t2n["e0_full_forked"]["full_tgc_totals"],
        })

    # 6. Colab A100: DeepSeek-R1-Distill-Llama-8B (Llama-3.1, completed)
    t2b_p = t2_root / "t2b/t2b_deepseek_llama8b_summary.json"
    if t2b_p.is_file():
        t2b = json.loads(t2b_p.read_text())
        entries.append({
            "id": "colab_a100_deepseek_m4",
            "short_label": "A100\nDS-8B",
            "hardware": "Colab A100-40GB (\\texttt{sm\\_80})",
            "model": "DeepSeek-R1-Llama-8B",
            "M": 4, "N": 18, "total_cells": 72, "n_reps": 1,
            "e0_s": t2b["e0_full_forked"]["controller_wall_s"], "e0_sd": 0.0,
            "e2_s": t2b["e2_gateaudit"]["controller_wall_s"], "e2_sd": 0.0,
            "p1_s": t2b["e2_gateaudit"]["p1_wall_s"],
            "audit_s": t2b["e2_gateaudit"]["audit_wall_s"],
            "wall_saving_pct": t2b["comparison"]["wall_clock_saving_pct"],
            "speedup_x": round(t2b["comparison"]["wall_clock_speedup_x"], 2),
            "cont_cells": int(t2b["e2_gateaudit"]["continuation_cells_purchased"]),
            "halted_cells": int(t2b["e2_gateaudit"]["halted_cells_total"]),
            "halting_mismatches": int(t2b["e2_gateaudit"]["halting_outcome_mismatches"]),
            "winner_match": bool(t2b["e2_gateaudit"]["exact_winner_match"]),
            "stat_elim": bool(t2b["e2_gateaudit"]["relies_on_statistical_elimination"]),
            "full_totals": t2b["e0_full_forked"]["full_tgc_totals"],
        })

    return {"entries": entries}


def write_generated_tables_and_macros(
    tier1: Dict[str, Any],
    patch: Dict[str, Any],
    ext_sum: Dict[str, Any],
    live_data: Dict[str, Any],
    paper_dir: pathlib.Path,
) -> None:
    """Write `paper/generated_tables.tex` and `paper/generated_metrics.tex` from exact verified JSON."""
    ft2 = patch["fair_table2_with_env_baselines"]
    swe_cl = tier1["swe_m40_clean_scaling"]
    swe_fr = tier1["swe_m40_frontier_scaling"]
    k_usd = patch["swebench_k_usd_and_multi_m"]["k_usd_analysis"]
    rand10 = patch["swebench_k_usd_and_multi_m"]["random_10_subsets"]
    near_null = patch["near_null_nonvacuous_delta"]
    sens = patch["unified_hyperparam_sensitivity"]
    spot = patch["certified_envelope_spotcheck"]
    stoch = tier1["stochastic_rollout_composition"]

    # --- Table 1: Live GPU Closed-Loop Table ---
    t1_rows: List[str] = []
    for e in live_data["entries"]:
        e0_str = f"{e['e0_s']:.1f}$\\pm${e['e0_sd']:.1f}" if e["n_reps"] > 1 else f"{e['e0_s']:.1f}"
        e2_str = f"{e['e2_s']:.1f}$\\pm${e['e2_sd']:.1f}" if e["n_reps"] > 1 else f"{e['e2_s']:.1f}"
        is_aa = (e["cont_cells"] == 0)
        if e["n_reps"] > 1:
            sav_str = f"\\textbf{{{e['wall_saving_pct']:.1f}$\\pm${e['wall_saving_sd']:.1f}\\%}}"
        elif is_aa:
            sav_str = f"{e['wall_saving_pct']:.1f}\\% (A/A)"
        else:
            sav_str = f"\\textbf{{{e['wall_saving_pct']:.1f}\\%}}"
        t1_rows.append(
            f"{e['hardware']} & {e['model']} & {e['cont_cells']}/{e['total_cells']} & "
            f"{e['halting_mismatches']}/{e['halted_cells']} & {e0_str} & {e2_str} & "
            f"{sav_str} ({e['speedup_x']:.2f}$\\times$) & {'Yes' if e['winner_match'] else 'No'} \\\\"
        )

    has_n3 = any(e["n_reps"] > 1 for e in live_data["entries"])
    has_m8 = any(e["M"] == 8 for e in live_data["entries"])
    any_mism = any(e["halting_mismatches"] > 0 for e in live_data["entries"])
    extra_caps = []
    if has_n3:
        extra_caps.append(r"$n{=}3$ cold replicates (mean$\pm$SD)")
    if has_m8:
        extra_caps.append(r"an expanded candidate roster ($M{=}8$, $144$ cells)")
    extra_cap_str = (", plus " + " and ".join(extra_caps)) if extra_caps else ""
    mism_cap = (
        r"Four of five runs achieve $0$ Theorem~2(a) halting mismatches; high-batch \texttt{sm\_80} Triton at $M{=}8$ exhibits $1/107$ ($0.9\%$) batch-dependent drift (still certifying the exact winner), empirically motivating Corollary~\ref{cor:env_spot}(ii)."
        if any_mism else
        r"Every run achieves $0$ Theorem~2(a) halting invariance mismatches."
    )
    tab1_tex = "\n".join([
        r"\newcommand{\TableOneLiveGPU}{%",
        r"\begin{table*}[t]",
        r"\caption{Live closed-loop \texttt{AppWorld} \texttt{dev} evaluations ($n{=}1$/config, fixed E0$\to$E2 order, 6 disjoint families $= 18$ tasks; \texttt{test\_normal}/\texttt{test\_challenge} sealed) across three GPUs (\texttt{Qwen3-8B} plus two zero-signal \texttt{Llama-3.1} tie-break runs). Every arm verifies \texttt{/flush\_cache} eviction. Live savings validate Theorem~2 causal envelopes and Step-8 continuation (\texttt{stat\_elim=False} across A100 runs). \texttt{H100} Stage-0 E1 gives a $2.9\%$ A/A gap (E2 is $-19.8\%$ vs.\ E1); \texttt{DeepSeek-R1-Llama-8B} ($72/72$ halted, $0/72$ mismatches) shows a $10.1\%$ first-run cold-order bias (order-adjusted A100 savings $\approx 21\%\text{--}24\%$; Blackwell net negative). Four of five winners resolve via ties; high-batch \texttt{sm\_80} Triton ($M{=}8$) exhibits $1/107$ ($0.9\%$) halted and $3/26$ ($11.5\%$) continuation within-stack drift.}",
        r"\label{tab:live_gpu}",
        r"\centering\scriptsize\setlength{\tabcolsep}{3.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"Hardware \& Protocol & Model & Cont. Cells & Halting Mism. & Full E0 (s) & GateAudit E2 (s) & Wall Diff. & Exact Win \\",
        r"\midrule",
        *t1_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        r"}",
    ])

    # --- Table 2: Multi-Benchmark Audited Selection with Apples-to-Apples +Env Baselines ---
    t2_rows: List[str] = []
    for lbl, bk_key, unit_lbl in (
        (r"SWE-bench ($K{=}40$)", "swebench_step40", r"\$"),
        (r"HumanEval+", "humaneval_plus", "ms"),
        (r"MBPP+", "mbpp_plus", "ms"),
    ):
        for m_k, m_lbl in (("M=4", "4"), ("M=12", "12")):
            blk = ft2[bk_key][m_k]
            a = blk["arms"]
            tot_c = float(blk["total_cells"])
            env_p = 100.0 * blk["env_only"]["env_only_det_seq_mean_cells"] / tot_c
            u_p = 100.0 * a["unified"]["mean_cells"] / tot_c
            u_e = 100.0 * a["unified"]["err_rate"]
            mix_p = 100.0 * a["cpps_mix"]["mean_cells"] / tot_c
            wce_p = 100.0 * a["wor_cs_env"]["mean_cells"] / tot_c
            wc_p = 100.0 * a["wor_cs"]["mean_cells"] / tot_c
            np_env_p = 100.0 * a["np_ci_bonf_env"]["mean_cells"] / tot_c
            np_env_e = 100.0 * a["np_ci_bonf_env"]["err_rate"]
            sh_env_e = 100.0 * a["sh_env_1x"]["err_rate"]
            ucb_env_e = 100.0 * a["ucb_env_1x"]["err_rate"]
            # Bold ONLY the lowest displayed (rounded to 0.1%) certified mean per row
            best_cert_r = min(round(env_p, 1), round(mix_p, 1), round(u_p, 1), round(wce_p, 1), round(wc_p, 1))
            def _fmt(val):
                s = f"{val:.1f}\\%"
                return f"\\textbf{{{s}}}" if round(val, 1) == best_cert_r else s
            mix_s = _fmt(mix_p)
            u_s = _fmt(u_p)
            wce_s = _fmt(wce_p)
            t2_rows.append(
                f"{lbl} & {m_lbl} & {env_p:.1f}\\% & {mix_s} & "
                f"{u_s} ({u_e:.1f}\\%) & {wce_s} & {wc_p:.1f}\\% & "
                f"{np_env_p:.1f}\\% ({np_env_e:.1f}\\%) & {sh_env_e:.1f}\\% / {ucb_env_e:.1f}\\% \\\\"
            )

    tab2_tex = "\n".join([
        r"\newcommand{\TableTwoBenchmarks}{%",
        r"\begin{table*}[t]",
        r"\caption{Multi-benchmark audited selection ($\delta{=}0.05$, $b{=}16$; $200$ seeds for certified/non-refit methods, $100$/$50$ seeds for periodic-refit \texttt{Native PULSE} at $M{=}4$/$12$). Every \texttt{+Env} comparator receives the \emph{exact same} $\mathcal{F}_0$ envelope $\mathcal{K}_0$. Cells are \% of $NM$ (bold: lowest certified mean per row; all certified arms have $\le 0.5\%$ empirical error, one-sided 95\% CP upper $\le 2.4\%$). \texttt{UCB-E+Env} spends $1\times$ \texttt{Unified}'s cell budget; \texttt{SH+Env} caps at $1\times$ and under-spends on \texttt{SWE-bench} when arms exhaust unsettled pools ($634/926$ at $M{=}4$, $1{,}282/2{,}321$ at $M{=}12$). \texttt{SWE-bench} $K{=}40$ uses counterfactual trajectory truncation (envelope exact by construction).}",
        r"\label{tab:benchmarks}",
        r"\centering\scriptsize\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"Benchmark & $M$ & Env-Only & CPPS-Mix & Unified (Err) & WOR-CS+Env & WOR-CS & PULSE CI+Env (Err) & SH/UCB+Env Err \\",
        r"\midrule",
        *t2_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        r"}",
    ])

    # --- Appendix Table A1: Large-M Scaling (M=4..40) on SWE-bench Verified ---
    ta1_rows: List[str] = []
    for m in (4, 8, 12, 20, 30, 40):
        bf = swe_fr[f"M={m}"]
        af = bf["arms"]
        cl_str = "---"
        if f"M={m}" in swe_cl:
            bc = swe_cl[f"M={m}"]
            ac = bc["arms"]
            cl_str = f"{ac['atom_cpps_env_mix']['mean_cells']:.0f} / {ac['gateaudit_unified']['mean_cells']:.0f} / {ac['pp_lucb_env']['mean_cells']:.0f}"
        r10_str = "---"
        if f"M={m}" in rand10:
            r1 = rand10[f"M={m}"]
            r10_str = f"{r1['mean_env_only_cells']:.0f} / {r1['mean_unified_cells']:.0f} / {r1['mean_wor_cs_env_cells']:.0f}"
        ta1_rows.append(
            f"{m} & {500*m:,} & {bf['env_only']['env_only_det_seq_mean_cells']:.0f} & "
            f"{af['atom_cpps_env_fixed']['mean_cells']:.0f} & {af['atom_cpps_env_mix']['mean_cells']:.0f} & "
            f"\\textbf{{{af['gateaudit_unified']['mean_cells']:.0f}}} & {af['pp_lucb_env']['mean_cells']:.0f} & "
            f"{af['wor_cs_lucb']['mean_cells']:.0f} & {cl_str} & {r10_str} \\\\"
        )

    tab_a1 = "\n".join([
        r"\newcommand{\TableAppScaling}{%",
        r"\begin{table*}[t]",
        r"\caption{Large-$M$ scaling on 40 real \texttt{SWE-bench Verified} \texttt{mini-swe-agent} runs ($N{=}500$, $K{=}40$, $\delta{=}0.05$, $100$ seeds per Frontier/Clean cell---accounting for $<1\%$ MC difference vs.\ Table~\ref{tab:benchmarks}'s $200$-seed block; all empirical errors $0.0\%$). Left columns report mean paid cells on the proxy-inverted Frontier roster; ``Clean'' reports CPPS-Mix / Unified / WOR-CS+Env on a curated non-inverted roster (selected using $S^*$ to isolate the $\hat{w}{=}w^\star$ regime); ``Rand-10'' reports Env-Only / Unified / WOR-CS+Env averaged over 10 uniform random $M$-subsets ($\times 10$ seeds each; $10/10$ inverted at $M{\in}\{12,30\}$).}",
        r"\label{tab:app_m40}",
        r"\centering\scriptsize\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}rrrrrrrrcc@{}}",
        r"\toprule",
        r"$M$ & $NM$ & Env-Only & CPPS-Fix & CPPS-Mix & \textbf{Unified} & WOR-CS+Env & WOR-CS & Clean (Mix/Uni/WCE) & Rand-10 (Env/Uni/WCE) \\",
        r"\midrule",
        *ta1_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        r"}",
    ])

    # --- Appendix Table A2: Honest SWE-bench K in {10,15,20,40} USD vs Cell Cost ---
    ta2_rows: List[str] = []
    for m in (4, 12, 40):
        bm = k_usd[f"M={m}"]
        full_u = bm["full_total_usd"]
        wc = bm["wor_cs_noproxy"]
        for K in (10, 15, 20, 40):
            bk = bm[f"K={K}"]
            ta2_rows.append(
                f"{m} & {K} & {bk['halted_frac_pct']:.1f}\\% & {bk['unified_cell_saving_pct']:.1f}\\% & "
                f"\\${full_u:,.0f} & \\${wc['mean_usd']:,.0f} ({wc['usd_saving_pct']:.1f}\\%) & "
                f"\\${bk['unified_mean_usd']:,.0f} ({bk['unified_usd_saving_pct']:.1f}\\%) & "
                f"{bk['unified_sunk_proxy_tail_usd_saving_pct']:.1f}\\% \\\\"
            )

    tab_a2 = "\n".join([
        r"\newcommand{\TableAppKUSD}{%",
        r"\begin{table*}[t]",
        r"\caption{Honest end-to-end API USD vs.\ verifier-cell accounting on \texttt{SWE-bench Verified} ($N{=}500$, $K \in \{10,15,20,40\}$, $20$ seeds per $(M,K)$ cell---accounting for minor MC variance vs.\ Table~\ref{tab:benchmarks}'s $200$ seeds). When Step-$K$ LLM API tokens are billed upfront across all $M$ arms without sunk prefixes, proxy-free \texttt{WOR-CS LUCB} spends fewer total USD at $M \ge 12$, motivating Stage-0 cost routing. When trajectories are sunk or cached (rightmost column), GateAudit saves $28.4\%\text{--}89.1\%$ of remaining tail USD.}",
        r"\label{tab:app_kusd}",
        r"\centering\scriptsize\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{@{}rrrrrrrr@{}}",
        r"\toprule",
        r"$M$ & $K$ & Halted \% & Cell Saving & Full USD & WOR-CS USD (Sav.) & Unified USD (Sav.) & Tail USD Sav. (Sunk $P_1$) \\",
        r"\midrule",
        *ta2_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        r"}",
    ])

    # --- Appendix Table A3: Certified Spot-Check + Near-Null + Stochastic Faithfulness ---
    ta3_rows: List[str] = []
    for k_lbl, k_key in (("0 (Unverified)", None), ("50", "K_spot=50"), ("100", "K_spot=100"), ("150", "K_spot=150")):
        vals = []
        for ek in ("eps=0.0", "eps=0.005", "eps=0.01", "eps=0.02"):
            if k_key is None:
                e_r = 100.0 * tier1["flaky_stress_test"]["swebench_under_halting"][ek]["directional_unified_err_rate"]
                c_r = tier1["flaky_stress_test"]["swebench_under_halting"][ek]["directional_unified_mean_cells"]
                vals.append(f"{e_r:.1f}\\% ({c_r:.0f})")
            else:
                d_e = spot[k_key][ek]
                vals.append(f"{100.0*d_e['err_rate']:.1f}\\% ({d_e['mean_cells']:.0f})")
        ta3_rows.append(f"{k_lbl} & " + " & ".join(vals) + r" \\")

    tab_a3 = "\n".join([
        r"\newcommand{\TableAppSpotCheck}{%",
        r"\begin{table}[t]",
        r"\caption{Hypergeometric Envelope Spot-Check (Violation-Rate Audit, Corollary~\ref{cor:env_spot}(ii)) under injected violation rate $\epsilon$ on skipped $\mathcal{K}_0$ cells (\texttt{SWE-bench} $M{=}4$, $|\mathcal{K}_0|{=}1{,}043$, $\delta_{\mathrm{spot}}{=}0.01$, $\delta_{\mathrm{aud}}{=}0.05$, $200$ seeds). Format: empirical wrong-winner rate (mean paid cells). Because the spot-check tests violation count $V$ rather than composing into a winner-risk bound without bound inflation, $K_{\mathrm{spot}}{\in}\{50,100\}$ still exceed $5\%$ at $\epsilon{=}2\%$ ($8.0\%, 5.5\%$); $K_{\mathrm{spot}}{=}150$ rejects $V{\ge}30$ ($2.88\%$) at $\delta_{\mathrm{spot}}{=}0.01$, detects $94.0\%$ of corrupted runs at $\epsilon{=}2\%$, and cuts empirical error from $31.5\%$ to $0.0\%$.}",
        r"\label{tab:app_spotcheck}",
        r"\centering\scriptsize\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"$K_{\mathrm{spot}}$ & $\epsilon{=}0\%$ & $\epsilon{=}0.5\%$ & $\epsilon{=}1.0\%$ & $\epsilon{=}2.0\%$ \\",
        r"\midrule",
        *ta3_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"}",
    ])

    # --- Appendix Table A4: Stochastic Rollout Composition + Near-Null Delta Tightness ---
    st_rows = []
    for r_k in ("R=1", "R=3", "R=5"):
        sr = stoch[r_k]
        st_rows.append(
            f"{sr['R_replicates']} & {sr['total_cells']:,} & {sr['mean_paid_cells']:.1f} & "
            f"\\textbf{{{sr['cell_saving_pct']:.1f}\\%}} & {100.0*sr['matrix_err_rate']:.2f}\\% & "
            f"{100.0*sr['oracle_pop_err_rate']:.2f}\\% & {100.0*sr['composed_pop_err_rate']:.2f}\\% \\\\"
        )
    tab_a4 = "\n".join([
        r"\newcommand{\TableAppStochastic}{%",
        r"\begin{table}[t]",
        r"\caption{Empirical verification of Proposition~\ref{prop:stochastic} ($\delta$-Faithfulness to Full Evaluation under stochastic rollouts, $N{=}120$, $M{=}4$, $300$ trials, $\delta_{\mathrm{audit}}{=}0.025$). Auditing the realized $NR \times M$ replicate matrix yields $0.00\%$ matrix error and identical population error to exhaustive evaluation while saving $76.3\%\text{--}86.0\%$ of cells.}",
        r"\label{tab:app_stochastic}",
        r"\centering\scriptsize\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}rrrrccc@{}}",
        r"\toprule",
        r"$R$ & $NMR$ & Paid Cells & Saving & Mat.\ Err & Full Pop.\ Err & Audit Pop.\ Err \\",
        r"\midrule",
        *st_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"}",
    ])

    tables_tex = "\n\n".join([tab1_tex, tab2_tex, tab_a1, tab_a2, tab_a3, tab_a4]) + "\n"
    (paper_dir / "generated_tables.tex").write_text(tables_tex, encoding="utf-8")

    # Write key macros for prose consistency
    macros = [
        f"\\newcommand{{\\SweCleanMThirtyMixCells}}{{{swe_cl['M=30']['arms']['atom_cpps_env_mix']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\SweCleanMThirtyUniCells}}{{{swe_cl['M=30']['arms']['gateaudit_unified']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\SweCleanMThirtyWceCells}}{{{swe_cl['M=30']['arms']['pp_lucb_env']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\SweCleanMThirtyEnvCells}}{{{swe_cl['M=30']['env_only']['env_only_det_seq_mean_cells']:.1f}}}",
        f"\\newcommand{{\\SweFrontMFortyUniCells}}{{{swe_fr['M=40']['arms']['gateaudit_unified']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\SweFrontMFortyFixCells}}{{{swe_fr['M=40']['arms']['atom_cpps_env_fixed']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\SweFrontMFortyEnvCells}}{{{swe_fr['M=40']['env_only']['env_only_det_seq_mean_cells']:.1f}}}",
        f"\\newcommand{{\\SweFrontMFortyWceCells}}{{{swe_fr['M=40']['arms']['pp_lucb_env']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\SweFrontMFortyWorcsCells}}{{{swe_fr['M=40']['arms']['wor_cs_lucb']['mean_cells']:.1f}}}",
        f"\\newcommand{{\\NearNullFixErr}}{{{100.0*near_null['cpps_fix']['err_rate']:.2f}\\%}}",
        f"\\newcommand{{\\NearNullMixErr}}{{{100.0*near_null['cpps_mix']['err_rate']:.2f}\\%}}",
        f"\\newcommand{{\\NearNullUniErr}}{{{100.0*near_null['unified']['err_rate']:.2f}\\%}}",
        f"\\newcommand{{\\SensSweMin}}{{{sens['swe12_cells_min']:.0f}}}",
        f"\\newcommand{{\\SensSweMax}}{{{sens['swe12_cells_max']:.0f}}}",
        f"\\newcommand{{\\SensMbppMin}}{{{sens['mbpp12_cells_min']:.0f}}}",
        f"\\newcommand{{\\SensMbppMax}}{{{sens['mbpp12_cells_max']:.0f}}}",
        f"\\newcommand{{\\StochRFiveSav}}{{{stoch['R=5']['cell_saving_pct']:.1f}\\%}}",
    ]
    (paper_dir / "generated_metrics.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    print(f"[OK] Wrote generated_tables.tex and generated_metrics.tex ({len(live_data['entries'])} live GPU rows)")


def main() -> int:
    paper_dir = REPO_ROOT / "paper"
    fig_dir = paper_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ext_sum = json.loads((REPO_ROOT / "runs/external_benchmarks/external_benchmarks_summary.json").read_text())
    tier1 = json.loads((REPO_ROOT / "runs/tier1_benchmarks/tier1_summary.json").read_text())
    patch = json.loads((REPO_ROOT / "runs/tier1_benchmarks/tier1_patch_summary.json").read_text())
    live_data = collect_live_gpu_data()

    render_fig1_architecture(fig_dir)
    render_fig2_m40_and_phase(tier1, patch, ext_sum, fig_dir)
    render_fig3_live_gpu(live_data, fig_dir)
    render_fig4_frontier_and_spotcheck(patch, tier1, fig_dir)
    write_generated_tables_and_macros(tier1, patch, ext_sum, live_data, paper_dir)
    print("[OK] All 4 ICML vector figures + tables + macros generated cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
