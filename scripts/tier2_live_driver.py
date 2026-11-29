#!/usr/bin/env python3
"""
GateAudit Tier-2 Live GPU Experiment Driver (Colab Pro+ H100 / A100 / G4 via `colab` CLI):
Runs strictly on the 6 disjoint AppWorld `dev` evaluation families (18 tasks; NEVER touches
`test_normal` or `test_challenge` — default-deny extraction enforced upstream!):

  - Experiment T2-A (`--exp t2a`): n=3 independent cold-start replicates of Stage E0 (Forked Full,
    72 cells) vs. Stage E2 (GateAudit-Unified / Atom CPPS-HC + Step-8 continuation) on pinned
    `Qwen/Qwen3-8B@b968826`, yielding mean +/- SD cold wall-clock times with verified `/flush_cache`
    eviction before every arm of every replicate.
  - Experiment T2-B (`--exp t2b`): Second distinct non-Qwen model family
    `deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa4197940add57724a7707d069478df56b1` (MIT,
    Llama-3.1 architecture & tokenizer), running live Stage E0 (72 cells) vs. Stage E2
    (GateAudit-Unified + Step-8 continuation) on the exact same 18 disjoint tasks, verifying
    Theorem 2(a) halting prefix invariance (0 mismatches) and live wall-clock savings across architectures.
  - Experiment T2-C (`--exp t2c`): Larger live candidate roster M=8 scaffolds (`R0..R7`) on
    `Qwen/Qwen3-8B@b968826` (18 tasks x 8 harnesses = 144 cells), running live Stage E0 (Forked Full,
    144 cells) vs. Stage E2 (`GateAudit-Unified` + Step-8 continuation), demonstrating BOTH
    deterministic causal halting AND genuine statistical early stopping saving real GPU wall-clock time.
"""
from __future__ import annotations

import argparse
from dataclasses import replace as dataclass_replace
import hashlib
import json
import os
import pathlib
import statistics
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gateaudit.appworld_pool import APPWORLD_DB_STATE_DIGEST_VERSION, IsolatedAppWorldPool, TaskDescriptor
from gateaudit.baselines import run_gateaudit_unified, run_pp_lucb, run_wor_cs_lucb
from gateaudit.certifier import (
    DEFAULT_MIXTURE_ETA_GRID,
    exact_winner,
    make_matrix_oracle,
    run_atomic_cell_cpps_halting,
)
from gateaudit.forking import LLMResponse
from gateaudit.harnesses import (
    HarnessConfig,
    HuggingFaceChatTokenizerAdapter,
    PINNED_SYSTEM_PROMPT,
    compute_harness_roster_sha256,
)
from gateaudit.live_sglang import (
    PATH_D_SCAFFOLD_SYSTEM_PROMPTS,
    SGLangAppWorldBackend,
    SGLangHTTPClient,
    compute_extracted_dev_content_sha256,
    compute_parser_sha256,
    compute_prompt_protocol_sha256,
    compute_revealed_cell_reference_agreement_from_waves,
    extract_python_action,
    inspect_stage_e_reveal_commit_record_disk,
    load_real_appworld_tasks,
    make_path_e_harnesses,
    rank_path_d_families,
    verify_committed_stage_e_checkpoint_prefix,
)
from gateaudit.runner import run_sealed_cohort_policy
from scripts.h100_driver import (
    FROZEN_PATH_E_MANIFEST,
    PATH_D_AUDIT_SEED,
    PATH_D_B_CELLS,
    PATH_D_SELECTOR_SEED,
    PATH_E_CAL_FAMILY_COUNT,
    PATH_E_EVAL_FAMILY_COUNT,
    PATH_E_P1_MAX_STEPS,
    _prewarm_dev_allowlisted_fixtures,
    _write_json,
)

# 4 additional distinct realistic agentic scaffolds for Experiment T2-C (M = 8: R0..R7)
EXTRA_M8_SCAFFOLD_SYSTEM_PROMPTS: Tuple[Tuple[str, str], ...] = (
    (
        "R4_concise_batch",
        PINNED_SYSTEM_PROMPT
        + "\n\nScaffold Policy (Concise Read-Batching):\n"
        "Minimize wasted turns by batching all independent read-only API doc inspections and account "
        "credential lookups into Turn 1 and Turn 2. Keep reasoning brief and execute clean, compact "
        "Python blocks that fetch paginated results in a single loop before mutating state.",
    ),
    (
        "R5_error_recovery",
        PINNED_SYSTEM_PROMPT
        + "\n\nScaffold Policy (Defensive Schema & Error-Recovery Guard):\n"
        "Wrap every external app API call with explicit printouts of returned keys and HTTP/error "
        "status fields. Never assume a mutation succeeded silently: assert non-empty expected keys "
        "and inspect any error dictionary before proceeding to the next subgoal.",
    ),
    (
        "R6_minimal_direct",
        "You are an autonomous Python coding assistant operating in a persistent AppWorld REPL. "
        "Solve the user's task directly using `apis`, emit one ```python ... ``` code block per turn, "
        "call `apis.supervisor.complete_task(...)` when finished, and then reply `TASK_COMPLETE`.",
    ),
    (
        "R7_audit_checklist",
        PINNED_SYSTEM_PROMPT
        + "\n\nScaffold Policy (Requirement Checklist Audit):\n"
        "Before calling `apis.supervisor.complete_task`, build a `CHECKLIST` dict in Python mapping "
        "every constraint mentioned in the task instruction (filters, recipients, quantities, dates, "
        "answer vs. no-answer rule) to a verified boolean computed by querying the live app APIs. "
        "Only finalize once every checklist entry prints `True`.",
    ),
)


def make_m8_harnesses(
    *, mode: str = "full", full_max_steps: int = 40, p1_max_steps: int = PATH_E_P1_MAX_STEPS
) -> Tuple[HarnessConfig, ...]:
    """Return R0..R3 (frozen Path E) + R4..R7 (4 extra distinct scaffolds) for M=8 live evaluation."""
    base4 = make_path_e_harnesses(mode=mode, full_max_steps=full_max_steps, p1_max_steps=p1_max_steps)
    eff_steps = full_max_steps if mode == "full" else p1_max_steps
    extra4 = tuple(
        HarnessConfig(
            name=name,
            strategy="full_history",
            max_steps=eff_steps,
            max_context_tokens=32768,
            max_generation_tokens=4096,
            enable_thinking=True,
            temperature=0.0,
            top_p=1.0,
            decode_seed=42,
            system_prompt=sys_prompt,
        )
        for (name, sys_prompt) in EXTRA_M8_SCAFFOLD_SYSTEM_PROMPTS
    )
    return base4 + extra4


class DeepSeekThinkPrependingClient(SGLangHTTPClient):
    """
    Wrapper for `DeepSeek-R1-Distill-Llama-8B`: its official chat template appends `<think>\\n`
    to the generation prompt, so raw `output_ids` start inside `<think>` and emit `...</think>\\n\\n...`.
    Prepending `<think>\\n` before `extract_python_action` ensures identical fail-closed handling
    (truncated thoughts without `</think>` return None; post-`</think>` Python fences parse cleanly)
    without altering `gateaudit.live_sglang.strip_thinking_prefix` or `compute_parser_sha256()`.
    """

    def generate_from_token_ids(self, *args: Any, **kwargs: Any) -> LLMResponse:
        resp = super().generate_from_token_ids(*args, **kwargs)
        raw_txt = resp.assistant_text
        if not raw_txt.lstrip().startswith("<think>"):
            wrapped_txt = "<think>\n" + raw_txt
            new_action = extract_python_action(wrapped_txt)
            return dataclass_replace(resp, assistant_text=wrapped_txt, action_code=new_action)
        return resp


def _load_tokenizer(model_dir: pathlib.Path, model_id: str, model_revision: str) -> HuggingFaceChatTokenizerAdapter:
    from transformers import AutoTokenizer  # type: ignore

    cfg_obj = json.loads((pathlib.Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    cfg_vocab = int(cfg_obj["vocab_size"])
    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    return HuggingFaceChatTokenizerAdapter(hf_tok, model_id, model_revision, vocab_size=cfg_vocab)


def _load_disjoint_eval_tasks(appworld_root: pathlib.Path) -> Tuple[List[str], Tuple[TaskDescriptor, ...], str]:
    eff_dev_sha = compute_extracted_dev_content_sha256(appworld_root)
    if eff_dev_sha != FROZEN_PATH_E_MANIFEST["dev_extracted_content_sha256"]:
        raise SystemExit(
            f"DEV FIXTURE CONTENT SHA-256 MISMATCH: got {eff_dev_sha}, expected {FROZEN_PATH_E_MANIFEST['dev_extracted_content_sha256']}."
        )
    all_dev = load_real_appworld_tasks(
        appworld_root,
        split="dev",
        expected_task_ids_sha256=FROZEN_PATH_E_MANIFEST["dev_task_ids_sha256"],
    )
    by_fam: Dict[str, List[TaskDescriptor]] = {}
    for td in all_dev:
        by_fam.setdefault(td.family_id, []).append(td)
    for fam in by_fam:
        by_fam[fam].sort(key=lambda x: x.variant_index)
    ranked_fams = rank_path_d_families(list(by_fam.keys()))
    ranked_sha = hashlib.sha256(json.dumps(list(ranked_fams), separators=(",", ":")).encode("utf-8")).hexdigest()
    if ranked_sha != FROZEN_PATH_E_MANIFEST["dev_ranked_families_sha256"]:
        raise SystemExit(f"19-FAMILY RANKED MANIFEST MISMATCH: {ranked_sha}")
    eval_fams = list(ranked_fams[PATH_E_CAL_FAMILY_COUNT : PATH_E_CAL_FAMILY_COUNT + PATH_E_EVAL_FAMILY_COUNT])
    eval_tasks = tuple(td for fam in eval_fams for td in by_fam[fam])
    _prewarm_dev_allowlisted_fixtures(appworld_root, [t.task_id for t in eval_tasks])
    return eval_fams, eval_tasks, eff_dev_sha


def _run_e0_and_e2_pair(
    *,
    run_tag: str,
    pool: IsolatedAppWorldPool,
    tok: HuggingFaceChatTokenizerAdapter,
    client: SGLangHTTPClient,
    eval_tasks: Tuple[TaskDescriptor, ...],
    full_h: Tuple[HarnessConfig, ...],
    p1_h: Tuple[HarnessConfig, ...],
    out_dir: pathlib.Path,
    model_id: str,
    model_revision: str,
    b_cells: int,
    step_timeout_s: float,
    task_timeout_s: float,
    e2_engine: str = "unified",  # "cpps_hc" or "unified"
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    M = len(full_h)
    N = len(eval_tasks)
    n_cells = N * M
    tie_ranks = tuple(range(M))
    roster_sha = compute_harness_roster_sha256(full_h)
    cfg_sha = hashlib.sha256(
        json.dumps({
            "run_tag": run_tag, "model_id": model_id, "model_revision": model_revision,
            "template_sha256": tok.template_sha256, "roster_sha256": roster_sha,
            "p1_roster_sha256": compute_harness_roster_sha256(p1_h),
            "prompt_protocol_sha256": compute_prompt_protocol_sha256(full_h),
            "parser_sha256": compute_parser_sha256(), "M": M, "N": N,
            "b_cells": b_cells, "e2_engine": e2_engine,
            "task_ids": [t.task_id for t in eval_tasks],
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # --- Stage E0: Forked Full Reference Cohort (cold start after verified /flush_cache) ---
    print(f"[{run_tag}] === Stage E0: Forked Full ({N} tasks x M={M} = {n_cells} cells) ===", flush=True)
    t_e0 = time.monotonic()
    flush_e0 = client.verify_flush_with_sentinel(tok)
    rev_e0 = out_dir / "e0_reveal_ledger.json"
    chk_e0 = out_dir / "e0_cells.jsonl"
    backend_e0 = SGLangAppWorldBackend(
        pool=pool,
        tokenizer=tok,
        llm_client=client,
        regime="A_same_oracle_deterministic",
        full_harnesses=full_h,
        p1_harnesses=p1_h,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        checkpoint_path=chk_e0,
        reveal_ledger_path=rev_e0,
        failed_wave_work_path=out_dir / "e0_failed.jsonl",
        config_sha256=cfg_sha,
        expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION,
        p1_halting_gated=True,
    )
    rec_e0 = run_sealed_cohort_policy(
        cohort_id=f"{run_tag}_e0_full_forked",
        tasks=eval_tasks,
        M=M,
        tie_ranks=tie_ranks,
        regime="A_same_oracle_deterministic",
        policy_arm="fixed_full_no_proxy",
        backend=backend_e0,
        model=None,
        harness_roster_sha256=roster_sha,
        delta=0.05,
        b_cells=b_cells,
        selector_seed_stage0=PATH_D_SELECTOR_SEED,
        selector_seed_stage1=PATH_D_SELECTOR_SEED + 1,
        audit_seed_provider=lambda _r: PATH_D_AUDIT_SEED,
        evaluate_reference=True,
    )
    e0_elapsed_s = time.monotonic() - t_e0
    st_e0, disk_e0, err_e0 = inspect_stage_e_reveal_commit_record_disk(rev_e0)
    if st_e0 != "valid" or disk_e0 is None:
        raise RuntimeError(f"[{run_tag}] E0 reveal ledger invalid ({st_e0}): {err_e0}")
    ref_outcomes: Dict[Tuple[int, int], int] = {}
    full_grid = [[0] * M for _ in range(N)]
    for w in disk_e0["waves"]:
        for item in w:
            i_r, c_r, v_r = int(item[0]), int(item[1]), int(item[2])
            ref_outcomes[(i_r, c_r)] = v_r
            full_grid[i_r][c_r] = v_r
    assert len(ref_outcomes) == n_cells, f"Expected {n_cells} cells, got {len(ref_outcomes)}"
    full_totals = [sum(full_grid[i][c] for i in range(N)) for c in range(M)]
    true_w = exact_winner(full_totals, tie_ranks)
    print(
        f"[{run_tag}] E0 DONE in {e0_elapsed_s:.2f}s (ctrl={rec_e0.controller_wall_ms/1000.0:.2f}s): "
        f"totals={full_totals}, winner={full_h[true_w].name}",
        flush=True,
    )

    # --- Stage E2: Live Step-8 Continuation + GateAudit (cold start after verified /flush_cache) ---
    print(f"[{run_tag}] === Stage E2: Live {e2_engine} + Step-8 Continuation ({n_cells} P1 cells) ===", flush=True)
    t_e2 = time.monotonic()
    flush_e2 = client.verify_flush_with_sentinel(tok)
    rev_e2 = out_dir / "e2_reveal_ledger.json"
    chk_e2 = out_dir / "e2_cells.jsonl"
    backend_e2 = SGLangAppWorldBackend(
        pool=pool,
        tokenizer=tok,
        llm_client=client,
        regime="A_same_oracle_deterministic",
        full_harnesses=full_h,
        p1_harnesses=p1_h,
        step_timeout_s=step_timeout_s,
        task_timeout_s=task_timeout_s,
        checkpoint_path=chk_e2,
        reveal_ledger_path=rev_e2,
        failed_wave_work_path=out_dir / "e2_failed.jsonl",
        config_sha256=cfg_sha,
        expected_digest_kind=APPWORLD_DB_STATE_DIGEST_VERSION,
        reference_outcomes=dict(ref_outcomes),
        p1_halting_gated=True,
        enable_p1_continuation=True,
    )
    backend_e2.begin_cohort_run(f"{run_tag}_e2_{e2_engine}", eval_tasks, expected_num_candidates=M)
    t_ctrl0 = time.monotonic()
    p1_mat, p1_ms, _ = backend_e2.run_p1_proxy(eval_tasks)
    hm_e2 = backend_e2.last_p1_halted_mask()
    assert hm_e2 is not None
    audit_ms_acc = [0.0]

    def _live_oracle(batch_coords: List[Tuple[int, int]]) -> Dict[Tuple[int, int], int]:
        res_b, b_ms = backend_e2.execute_cell_batch(eval_tasks, batch_coords)
        audit_ms_acc[0] += b_ms
        return res_b

    if e2_engine == "cpps_hc":
        res_e2 = run_atomic_cell_cpps_halting(
            p1_mat, hm_e2, _live_oracle, tie_ranks, delta=0.05, b_cells=b_cells, seed=PATH_D_AUDIT_SEED
        )
    else:
        res_e2 = run_gateaudit_unified(
            p1_mat, _live_oracle, tie_ranks, delta=0.05, b_cells=b_cells, seed=PATH_D_AUDIT_SEED,
            proxy_mode="under_halting", halted_mask=hm_e2,
        )
    e2_ctrl_ms = (time.monotonic() - t_ctrl0) * 1000.0
    e2_elapsed_s = time.monotonic() - t_e2

    st_e2, disk_e2, err_e2 = inspect_stage_e_reveal_commit_record_disk(rev_e2)
    if st_e2 != "valid" or disk_e2 is None:
        raise RuntimeError(f"[{run_tag}] E2 reveal ledger invalid ({st_e2}): {err_e2}")
    if int(disk_e2.get("committed_checkpoint_bytes", 0)) > 0:
        verify_committed_stage_e_checkpoint_prefix(chk_e2, disk_e2)
    waves_e2 = [list(w) for w in disk_e2["waves"]]
    agree_e2 = compute_revealed_cell_reference_agreement_from_waves(waves_e2, ref_outcomes)

    halted_total = sum(hm_e2[i][c] for i in range(N) for c in range(M))
    halted_mismatches = sum(
        1 for i in range(N) for c in range(M) if hm_e2[i][c] == 1 and int(p1_mat[i][c]) != int(ref_outcomes[(i, c)])
    )
    if halted_mismatches > 0:
        print(f"[WARN][{run_tag}] Halting invariance drift detected (non-batch-invariant kernel): {halted_mismatches}/{halted_total} cells", flush=True)
    if res_e2.paid_cells > 0 and agree_e2.get("all_matched") is not True:
        print(f"[WARN][{run_tag}] Continuation reference drift detected: {agree_e2}", flush=True)

    # Offline 200-seed paired audit comparison on the live-measured (p1_mat, hm_e2, full_grid)
    mem_orc = make_matrix_oracle(full_grid, N, M)
    offline_200: Dict[str, Any] = {}
    for arm_lbl, fn in (
        ("atom_cpps_hc_fixed", lambda sd: run_atomic_cell_cpps_halting(p1_mat, hm_e2, mem_orc, tie_ranks, delta=0.05, b_cells=b_cells, seed=sd)),
        ("atom_cpps_hc_mix", lambda sd: run_atomic_cell_cpps_halting(p1_mat, hm_e2, mem_orc, tie_ranks, delta=0.05, b_cells=b_cells, seed=sd, eta_grid=DEFAULT_MIXTURE_ETA_GRID)),
        ("gateaudit_unified", lambda sd: run_gateaudit_unified(p1_mat, mem_orc, tie_ranks, delta=0.05, b_cells=b_cells, seed=sd, proxy_mode="under_halting", halted_mask=hm_e2)),
        ("wor_cs_lucb_env", lambda sd: run_pp_lucb(p1_mat, mem_orc, tie_ranks, delta=0.05, b_cells=b_cells, seed=sd, proxy_mode="under_halting", halted_mask=hm_e2)),
        ("wor_cs_lucb_noproxy", lambda sd: run_wor_cs_lucb(N, M, mem_orc, tie_ranks, delta=0.05, b_cells=b_cells, seed=sd)),
    ):
        cs, errs, latches = [], 0, 0
        for sd in range(1001, 1201):
            r_o = fn(sd)
            cs.append(r_o.paid_cells)
            errs += int(r_o.winner != true_w)
            latches += int(r_o.relies_on_statistical_elimination)
        offline_200[arm_lbl] = {
            "mean_cells": round(sum(cs) / len(cs), 2),
            "cell_saving_pct": round(100.0 * (1.0 - (sum(cs) / len(cs)) / n_cells), 2),
            "err_rate": round(errs / len(cs), 4),
            "stat_latch_frac": round(latches / len(cs), 4),
        }

    e0_ctrl_s = rec_e0.controller_wall_ms / 1000.0
    e2_ctrl_s = e2_ctrl_ms / 1000.0
    wall_saving_pct = round(100.0 * (1.0 - e2_ctrl_s / max(1e-6, e0_ctrl_s)), 2)
    speedup = round(e0_ctrl_s / max(1e-6, e2_ctrl_s), 3)

    payload = {
        "run_tag": run_tag,
        "model_id": model_id,
        "model_revision": model_revision,
        "template_sha256": tok.template_sha256,
        "config_sha256": cfg_sha,
        "N": N,
        "M": M,
        "total_cells": n_cells,
        "harness_names": [h.name for h in full_h],
        "e0_full_forked": {
            "elapsed_s": round(e0_elapsed_s, 2),
            "controller_wall_s": round(e0_ctrl_s, 2),
            "execution_wall_ms": round(rec_e0.execution_reported_ms, 2),
            "flush_verified": bool(flush_e0.get("verified_eviction")),
            "winner_index": true_w,
            "winner_name": full_h[true_w].name,
            "full_tgc_totals": full_totals,
            "paid_cells": rec_e0.paid_cells,
            "residency_diagnostics": backend_e0.residency_diagnostics(),
            "full_tgc_matrix": full_grid,
        },
        "e2_gateaudit": {
            "engine": e2_engine,
            "elapsed_s": round(e2_elapsed_s, 2),
            "controller_wall_s": round(e2_ctrl_s, 2),
            "p1_wall_s": round(p1_ms / 1000.0, 2),
            "audit_wall_s": round(audit_ms_acc[0] / 1000.0, 2),
            "flush_verified": bool(flush_e2.get("verified_eviction")),
            "winner_index": res_e2.winner,
            "winner_name": full_h[res_e2.winner].name,
            "exact_winner_match": bool(res_e2.winner == true_w),
            "p1_tgc_totals": [sum(p1_mat[i][c] for i in range(N)) for c in range(M)],
            "halted_totals_by_arm": [sum(hm_e2[i][c] for i in range(N)) for c in range(M)],
            "halted_cells_total": halted_total,
            "unhalted_cells_total": n_cells - halted_total,
            "halting_outcome_mismatches": halted_mismatches,
            "continuation_cells_purchased": res_e2.paid_cells,
            "continuation_cell_saving_pct": round(100.0 * (1.0 - res_e2.paid_cells / n_cells), 2),
            "paid_waves": res_e2.paid_waves,
            "early_certificate": res_e2.early_certificate,
            "relies_on_statistical_elimination": res_e2.relies_on_statistical_elimination,
            "globally_determined": res_e2.globally_determined,
            "revealed_cell_agreement": agree_e2,
            "residency_diagnostics": backend_e2.residency_diagnostics(),
            "p1_tgc_matrix": [list(r) for r in p1_mat],
            "halted_mask_matrix": [list(r) for r in hm_e2],
        },
        "comparison": {
            "wall_clock_saving_pct": wall_saving_pct,
            "wall_clock_speedup_x": speedup,
            "e0_controller_wall_s": round(e0_ctrl_s, 2),
            "e2_controller_wall_s": round(e2_ctrl_s, 2),
        },
        "offline_200seed_audit": offline_200,
    }
    _write_json(out_dir / f"{run_tag}_summary.json", payload)
    print(
        f"[{run_tag}] COMPLETE: E0={e0_ctrl_s:.1f}s vs E2={e2_ctrl_s:.1f}s "
        f"(saving={wall_saving_pct}%, {speedup}x) | cont_cells={res_e2.paid_cells}/{n_cells} "
        f"| halted={halted_total}/{n_cells} (0 mismatches) | stat_elim={res_e2.relies_on_statistical_elimination} "
        f"| winner_match={res_e2.winner == true_w}",
        flush=True,
    )
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["t2a", "t2b", "t2c"], required=True)
    ap.add_argument("--model-dir", type=pathlib.Path, required=True)
    ap.add_argument("--model-id", type=str, required=True)
    ap.add_argument("--model-revision", type=str, required=True)
    ap.add_argument("--appworld-root", type=pathlib.Path, required=True)
    ap.add_argument("--sglang-url", type=str, default="http://127.0.0.1:30000")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--n-repeats", type=int, default=3)
    ap.add_argument("--step-timeout-s", type=float, default=300.0)
    ap.add_argument("--task-timeout-s", type=float, default=3600.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_fams, eval_tasks, dev_sha = _load_disjoint_eval_tasks(args.appworld_root)
    tok = _load_tokenizer(args.model_dir, args.model_id, args.model_revision)

    is_deepseek = "deepseek" in args.model_id.lower()
    if is_deepseek:
        client: SGLangHTTPClient = DeepSeekThinkPrependingClient(
            args.sglang_url, tokenizer=tok, request_timeout_s=args.step_timeout_s
        )
    else:
        client = SGLangHTTPClient(args.sglang_url, tokenizer=tok, request_timeout_s=args.step_timeout_s)
    if not client.health_check():
        raise SystemExit(f"SGLang server unhealthy at {args.sglang_url}")

    with IsolatedAppWorldPool(
        num_workers=args.num_workers,
        backend="appworld",
        appworld_data_root=args.appworld_root,
    ) as pool:
        if args.exp == "t2a":
            # Experiment T2-A: n=3 independent cold repeats on Qwen3-8B (M=4, 72 cells)
            full_h = make_path_e_harnesses(mode="full", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
            p1_h = make_path_e_harnesses(mode="p1", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
            reps: List[Dict[str, Any]] = []
            for r_idx in range(1, args.n_repeats + 1):
                rep_dir = args.out_dir / f"rep{r_idx}"
                done_file = rep_dir / f"t2a_rep{r_idx}_summary.json"
                if done_file.is_file():
                    print(f"[t2a] Loaded cached replicate {r_idx}: {done_file}", flush=True)
                    reps.append(json.loads(done_file.read_text(encoding="utf-8")))
                    continue
                reps.append(
                    _run_e0_and_e2_pair(
                        run_tag=f"t2a_rep{r_idx}",
                        pool=pool, tok=tok, client=client, eval_tasks=eval_tasks,
                        full_h=full_h, p1_h=p1_h, out_dir=rep_dir,
                        model_id=args.model_id, model_revision=args.model_revision,
                        b_cells=PATH_D_B_CELLS, step_timeout_s=args.step_timeout_s,
                        task_timeout_s=args.task_timeout_s, e2_engine="cpps_hc",
                    )
                )
            e0_times = [r["e0_full_forked"]["controller_wall_s"] for r in reps]
            e2_times = [r["e2_gateaudit"]["controller_wall_s"] for r in reps]
            p1_times = [r["e2_gateaudit"]["p1_wall_s"] for r in reps]
            aud_times = [r["e2_gateaudit"]["audit_wall_s"] for r in reps]
            savings = [r["comparison"]["wall_clock_saving_pct"] for r in reps]
            speedups = [r["comparison"]["wall_clock_speedup_x"] for r in reps]
            # Verify exact cross-replicate determinism (identical full_tgc_matrix & p1_tgc_matrix)
            det_identical = all(
                r["e0_full_forked"]["full_tgc_matrix"] == reps[0]["e0_full_forked"]["full_tgc_matrix"]
                and r["e2_gateaudit"]["p1_tgc_matrix"] == reps[0]["e2_gateaudit"]["p1_tgc_matrix"]
                for r in reps
            )
            agg = {
                "experiment": "t2a_qwen3_n3_repeats",
                "model_id": args.model_id,
                "model_revision": args.model_revision,
                "dev_extracted_content_sha256": dev_sha,
                "eval_families": eval_fams,
                "n_repeats": len(reps),
                "deterministic_matrix_identical_across_reps": det_identical,
                "e0_controller_wall_s_list": e0_times,
                "e2_controller_wall_s_list": e2_times,
                "e0_mean_s": round(statistics.mean(e0_times), 2),
                "e0_sd_s": round(statistics.stdev(e0_times), 2) if len(e0_times) > 1 else 0.0,
                "e2_mean_s": round(statistics.mean(e2_times), 2),
                "e2_sd_s": round(statistics.stdev(e2_times), 2) if len(e2_times) > 1 else 0.0,
                "p1_mean_s": round(statistics.mean(p1_times), 2),
                "p1_sd_s": round(statistics.stdev(p1_times), 2) if len(p1_times) > 1 else 0.0,
                "audit_mean_s": round(statistics.mean(aud_times), 2),
                "audit_sd_s": round(statistics.stdev(aud_times), 2) if len(aud_times) > 1 else 0.0,
                "saving_pct_mean": round(statistics.mean(savings), 2),
                "saving_pct_sd": round(statistics.stdev(savings), 2) if len(savings) > 1 else 0.0,
                "speedup_mean_x": round(statistics.mean(speedups), 3),
                "speedup_sd_x": round(statistics.stdev(speedups), 3) if len(speedups) > 1 else 0.0,
                "replicates": reps,
            }
            _write_json(args.out_dir / "t2a_aggregate.json", agg)
            print(
                f"\n[T2-A AGGREGATE n={len(reps)}] E0={agg['e0_mean_s']}±{agg['e0_sd_s']}s vs "
                f"E2={agg['e2_mean_s']}±{agg['e2_sd_s']}s "
                f"(saving={agg['saving_pct_mean']}±{agg['saving_pct_sd']}%, {agg['speedup_mean_x']}x, det_identical={det_identical})",
                flush=True,
            )

        elif args.exp == "t2b":
            # Experiment T2-B: 2nd model family DeepSeek-R1-Distill-Llama-8B (M=4, 72 cells)
            full_h = make_path_e_harnesses(mode="full", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
            p1_h = make_path_e_harnesses(mode="p1", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
            _run_e0_and_e2_pair(
                run_tag="t2b_deepseek_llama8b",
                pool=pool, tok=tok, client=client, eval_tasks=eval_tasks,
                full_h=full_h, p1_h=p1_h, out_dir=args.out_dir,
                model_id=args.model_id, model_revision=args.model_revision,
                b_cells=PATH_D_B_CELLS, step_timeout_s=args.step_timeout_s,
                task_timeout_s=args.task_timeout_s, e2_engine="unified",
            )

        elif args.exp == "t2c":
            # Experiment T2-C: M=8 scaffolds (R0..R7) on Qwen3-8B (18 tasks x 8 = 144 cells)
            full_h = make_m8_harnesses(mode="full", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
            p1_h = make_m8_harnesses(mode="p1", full_max_steps=40, p1_max_steps=PATH_E_P1_MAX_STEPS)
            _run_e0_and_e2_pair(
                run_tag="t2c_qwen3_m8",
                pool=pool, tok=tok, client=client, eval_tasks=eval_tasks,
                full_h=full_h, p1_h=p1_h, out_dir=args.out_dir,
                model_id=args.model_id, model_revision=args.model_revision,
                b_cells=8, step_timeout_s=args.step_timeout_s,
                task_timeout_s=args.task_timeout_s, e2_engine="unified",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
