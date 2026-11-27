#!/usr/bin/env python3
"""
Reproducible 200-seed offline replay & diagnostics entry point for Phase-1b dev calibration matrices.

Reconstructs the 57x4 binary Full and P1 matrices directly from `phase1b_full_cells.jsonl` and
`phase1b_p1_cells.jsonl` (fail-closed on missing/non-OK/non-binary entries), verifies intact
19-family ordering, runs exact paired 200-seed replay (`seeds = 100..299`, `b_cells = 16`,
`delta = 0.05`, `tie_ranks = (0, 1, 2, 3)`), and writes canonical `phase1b_dev_analysis.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateaudit.baselines import (
    run_atomic_cell_alpha_adaptive,
    run_pulse_ext,
    run_row_alpha_adaptive,
    run_ucbe_fixed_budget,
)
from gateaudit.certifier import (
    exact_winner,
    make_matrix_oracle,
    run_atomic_cell_cpps,
    run_full_cell_polling,
    run_full_row_polling,
    run_row_cpps,
)
from gateaudit.harnesses import ProxyFallbackTracker


HARNESS_NAMES = (
    "C0_full_history",
    "C1_sliding_window",
    "C2_observation_masking",
    "C3_working_memory",
)
TIE_RANKS = (0, 1, 2, 3)
SEEDS_200 = list(range(100, 300))
BUDGETS = (40, 80, 120, 160, 200)
PINNED_PHASE1B_FULL_SHA256 = "fedf4146eb7c34567c8272515b236b9e250bd32428867006871c6c44310c4c1a"
PINNED_PHASE1B_P1_SHA256 = "4a03772fc04e5b1a6ab3811a8ebfe40fe972f5146d7aa03b8bd0cf66a9237644"


def _file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _load_strict_cells(path: pathlib.Path) -> Dict[Tuple[str, int], Dict[str, Any]]:
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("status") != "ok":
            raise ValueError(f"{path}:{lineno}: non-OK status={rec.get('status')!r}")
        tgc = rec.get("tgc_pass")
        if type(tgc) is not int or tgc not in (0, 1):
            raise ValueError(f"{path}:{lineno}: non-binary tgc_pass={tgc!r}")
        cand = rec.get("candidate")
        if type(cand) is not int or cand not in (0, 1, 2, 3):
            raise ValueError(f"{path}:{lineno}: unexpected candidate index {cand!r} (expected 0..3).")
        key = (str(rec["task_id"]), cand)
        if key in out:
            raise ValueError(f"{path}:{lineno}: duplicate key {key!r} (refusing silent overwrite).")
        out[key] = rec
    return out


def analyze_phase1b_dir(
    run_dir: pathlib.Path,
    out_path: pathlib.Path | None = None,
    *,
    verify_pinned_sha256: bool = True,
) -> Dict[str, Any]:
    full_path = run_dir / "phase1b_full_cells.jsonl"
    p1_path = run_dir / "phase1b_p1_cells.jsonl"
    full_sha = _file_sha256(full_path)
    p1_sha = _file_sha256(p1_path)
    if verify_pinned_sha256:
        if full_sha != PINNED_PHASE1B_FULL_SHA256:
            raise ValueError(f"phase1b_full_cells.jsonl SHA-256 mismatch: {full_sha} != {PINNED_PHASE1B_FULL_SHA256}")
        if p1_sha != PINNED_PHASE1B_P1_SHA256:
            raise ValueError(f"phase1b_p1_cells.jsonl SHA-256 mismatch: {p1_sha} != {PINNED_PHASE1B_P1_SHA256}")
    full_map = _load_strict_cells(full_path)
    p1_map = _load_strict_cells(p1_path)

    if set(full_map.keys()) != set(p1_map.keys()):
        raise ValueError("P1 and Full checkpoint key sets do not match.")
    cand_set = {c for (_tid, c) in full_map.keys()}
    if cand_set != {0, 1, 2, 3}:
        raise ValueError(f"Expected exact 4 candidate columns {{0,1,2,3}}, got {sorted(cand_set)}.")
    task_ids = sorted({tid for (tid, _c) in full_map.keys()})
    if len(task_ids) != 57:
        raise ValueError(f"Expected 57 dev tasks, got {len(task_ids)}.")
    by_fam: Dict[str, List[int]] = {}
    for tid in task_ids:
        fam, var_s = tid.rsplit("_", 1)
        by_fam.setdefault(fam, []).append(int(var_s))
    if len(by_fam) != 19 or any(sorted(vs) != [1, 2, 3] for vs in by_fam.values()):
        raise ValueError(f"Expected 19 intact 3-variant dev families, got {len(by_fam)} families.")
    for tid in task_ids:
        for c in range(4):
            if (tid, c) not in full_map or (tid, c) not in p1_map:
                raise ValueError(f"Missing cell ({tid}, {c}) in Full or P1 ledger.")
    full_grid = [[int(full_map[(tid, c)]["tgc_pass"]) for c in range(4)] for tid in task_ids]
    p1_grid = [[int(p1_map[(tid, c)]["tgc_pass"]) for c in range(4)] for tid in task_ids]

    full_tots = [sum(full_grid[i][c] for i in range(57)) for c in range(4)]
    p1_tots = [sum(p1_grid[i][c] for i in range(57)) for c in range(4)]
    true_w = exact_winner(full_tots, TIE_RANKS)
    sorted_tots = sorted(full_tots, reverse=True)

    p1_diag = ProxyFallbackTracker().evaluate_and_record(p1_grid, full_grid, TIE_RANKS)

    common_offset_rows = 0
    any_err_rows = 0
    for i in range(57):
        diffs = [full_grid[i][c] - p1_grid[i][c] for c in range(4)]
        if any(d != 0 for d in diffs):
            any_err_rows += 1
            if len(set(diffs)) == 1:
                common_offset_rows += 1

    replay: Dict[str, Any] = {}
    for name, fn in [
        ("row_cpps", lambda s: run_row_cpps(p1_grid, make_matrix_oracle(full_grid, 57, 4), TIE_RANKS, delta=0.05, b_cells=16, seed=s)),
        ("atom_cpps", lambda s: run_atomic_cell_cpps(p1_grid, make_matrix_oracle(full_grid, 57, 4), TIE_RANKS, delta=0.05, b_cells=16, seed=s)),
        ("row_alpha", lambda s: run_row_alpha_adaptive(p1_grid, make_matrix_oracle(full_grid, 57, 4), TIE_RANKS, delta=0.05, b_cells=16, seed=s)),
        ("atom_alpha", lambda s: run_atomic_cell_alpha_adaptive(p1_grid, make_matrix_oracle(full_grid, 57, 4), TIE_RANKS, delta=0.05, b_cells=16, seed=s)),
        ("row_poll", lambda s: run_full_row_polling(57, 4, make_matrix_oracle(full_grid, 57, 4), TIE_RANKS, delta=0.05, b_cells=16, seed=s)),
        ("cell_poll", lambda s: run_full_cell_polling(57, 4, make_matrix_oracle(full_grid, 57, 4), TIE_RANKS, delta=0.05, b_cells=16, seed=s)),
    ]:
        rs = [fn(s) for s in SEEDS_200]
        replay[name] = {
            "mean_cells": round(sum(r.paid_cells for r in rs) / len(rs), 2),
            "mean_tasks": round(sum(r.paid_tasks for r in rs) / len(rs), 2),
            "mean_waves": round(sum(r.paid_waves for r in rs) / len(rs), 2),
            "early_cert_rate": round(sum(1 for r in rs if r.early_certificate) / len(rs), 4),
            "completion_rate": round(sum(1 for r in rs if r.used_completion) / len(rs), 4),
            "err_rate": round(sum(1 for r in rs if r.winner != true_w) / len(rs), 4),
            "wrong_early_certs": sum(1 for r in rs if r.early_certificate and r.winner != true_w),
        }

    for b in BUDGETS:
        p_err = sum(1 for s in SEEDS_200 if run_pulse_ext(p1_grid, make_matrix_oracle(full_grid, 57, 4), TIE_RANKS, budget_cells=b, seed=s).winner != true_w)
        u_err = sum(1 for s in SEEDS_200 if run_ucbe_fixed_budget(57, 4, make_matrix_oracle(full_grid, 57, 4), TIE_RANKS, budget_cells=b, seed=s).winner != true_w)
        replay[f"pulse_ext_at_{b}"] = {"err_rate": round(p_err / len(SEEDS_200), 4)}
        replay[f"ucbe_at_{b}"] = {"err_rate": round(u_err / len(SEEDS_200), 4)}

    report = {
        "input_files_sha256": {
            "phase1b_full_cells.jsonl": full_sha,
            "phase1b_p1_cells.jsonl": p1_sha,
            "verified_pinned": verify_pinned_sha256,
        },
        "seed_manifest": {"start": SEEDS_200[0], "end": SEEDS_200[-1], "count": len(SEEDS_200), "delta": 0.05, "b_cells": 16},
        "task_ids": task_ids,
        "full_tgc_totals": dict(zip(HARNESS_NAMES, full_tots)),
        "p1_tgc_totals": dict(zip(HARNESS_NAMES, p1_tots)),
        "true_winner": HARNESS_NAMES[true_w],
        "top_two_margin": sorted_tots[0] - sorted_tots[1],
        "p1_diagnostics": {
            "all_candidates_agree_frac": p1_diag.all_candidates_agree_frac,
            "total_disagreement_pairs": p1_diag.total_disagreement_pairs,
            "proxy_margin_error_rate_on_disagreements": p1_diag.proxy_margin_error_rate_on_disagreements,
            "proxy_margin_error_rate_on_full_tie_rows": p1_diag.proxy_margin_error_rate_on_full_tie_rows,
            "cheap_winner_matches_full_winner": p1_diag.cheap_winner_matches_full_winner,
            "decision": p1_diag.decision,
        },
        "common_offset_rows": common_offset_rows,
        "any_err_rows": any_err_rows,
        "replay_200seeds": replay,
        "full_tgc_matrix": full_grid,
        "p1_tgc_matrix": p1_grid,
    }
    if out_path is not None:
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproducible 200-seed Phase-1b dev replay analyzer.")
    ap.add_argument("--run-dir", type=pathlib.Path, default=REPO_ROOT / "runs" / "modal_h100" / "phase1b_dev_v3")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()
    out_p = args.out or (args.run_dir / "phase1b_dev_analysis.json")
    rep = analyze_phase1b_dir(args.run_dir, out_p)
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith("_matrix") and k != "task_ids"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
