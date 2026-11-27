#!/usr/bin/env python3
"""
GateAudit Step-2 CPU-Only Modal Pre-Staging & Real-API Probe (Zero GPU Cost).

Downloads and caches into persistent Modal Volume `gateaudit-cache`:
  1. Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 -> /cache/hf/qwen3-8b-b968826
  2. AppWorld dataset (appworld==0.1.3.post1) -> /cache/appworld

Then verifies on container-local /tmp NVMe (zero H100 spend):
  - Official split counts only (NEVER inspects protected test_normal / test_challenge contents)
  - Real AppWorld dev task structure, world.execute(), world.task_completed(), world.evaluate()
  - Real IsolatedAppWorldPool(backend="appworld") interactive & batch lifecycle + worker_dirty status
  - Real HuggingFaceChatTokenizerAdapter with pinned Qwen3-8B tokenizer
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import modal

APP_NAME = "gateaudit-prestage-cpu"
VOLUME_NAME = "gateaudit-cache"
MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "ca-certificates")
    .pip_install(
        "appworld==0.1.3.post1",
        "huggingface_hub>=0.28.0",
        "hf_transfer>=0.1.9",
        "transformers==4.51.3",
        "jinja2>=3.1.0",
        "httpx>=0.27.0,<0.28.0",
        "pytest>=8.0.2,<9.0.0",
    )
    .run_commands("appworld install")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(REPO_ROOT / "gateaudit"), remote_path="/workspace/gateaudit")
)


@app.function(
    image=cpu_image,
    volumes={"/cache": cache_vol},
    cpu=4.0,
    memory=16384,
    timeout=1800,
)
def prestage_and_probe() -> dict:
    t_all = time.perf_counter()
    sys.path.insert(0, "/workspace")

    # 1. Download pinned Qwen/Qwen3-8B weights + tokenizer to persistent Volume
    model_dir = pathlib.Path("/cache/hf/qwen3-8b-b968826")
    marker_hf = model_dir / ".gateaudit_pinned_ok"
    t0 = time.perf_counter()
    if not marker_hf.exists():
        print(f"[prestage] Downloading {MODEL_ID} @ {MODEL_REVISION} to {model_dir} ...", flush=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
        )
        marker_hf.write_text(f"{MODEL_ID}@{MODEL_REVISION}\n", encoding="utf-8")
        cache_vol.commit()
    else:
        print(f"[prestage] Found cached pinned model at {model_dir}", flush=True)
    hf_dl_s = time.perf_counter() - t0
    hf_files = sorted(p.name for p in model_dir.iterdir())
    hf_bytes = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())
    print(f"[prestage] HF snapshot ready in {hf_dl_s:.1f}s ({len(hf_files)} top entries, {hf_bytes / 1e9:.2f} GB)", flush=True)

    # 2. Download AppWorld data to persistent Volume
    aw_vol_root = pathlib.Path("/cache/appworld")
    marker_aw = aw_vol_root / ".gateaudit_appworld_013p1_ok"
    t1 = time.perf_counter()
    if not marker_aw.exists() or not (aw_vol_root / "data").is_dir():
        print(f"[prestage] Downloading AppWorld data into {aw_vol_root} ...", flush=True)
        aw_vol_root.mkdir(parents=True, exist_ok=True)
        env_aw = dict(os.environ)
        env_aw["APPWORLD_ROOT"] = str(aw_vol_root)
        help_p = subprocess.run(["appworld", "download", "data", "--help"], capture_output=True, text=True, env=env_aw)
        print("[prestage] appworld download data --help:", help_p.stdout, help_p.stderr, flush=True)
        # Try downloading to local /tmp first (fast NVMe unzip) then sync to /cache/appworld!
        tmp_dl = pathlib.Path("/tmp/appworld_dl")
        if tmp_dl.exists():
            shutil.rmtree(tmp_dl)
        tmp_dl.mkdir(parents=True, exist_ok=True)
        env_dl = dict(os.environ)
        env_dl["APPWORLD_ROOT"] = str(tmp_dl)
        cmd = ["appworld", "download", "data"]
        if "--root" in help_p.stdout:
            cmd += ["--root", str(tmp_dl)]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env_dl)
        print("[prestage] appworld download stdout:", proc.stdout[-3000:], flush=True)
        if proc.stderr:
            print("[prestage] appworld download stderr:", proc.stderr[-3000:], flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"appworld download failed (rc={proc.returncode})")
        if (aw_vol_root / "data").exists():
            shutil.rmtree(aw_vol_root / "data")
        shutil.copytree(tmp_dl / "data", aw_vol_root / "data")
        marker_aw.write_text("appworld==0.1.3.post1\n", encoding="utf-8")
        cache_vol.commit()
    else:
        print(f"[prestage] Found cached AppWorld data at {aw_vol_root}", flush=True)
    aw_dl_s = time.perf_counter() - t1

    # Ensure fast single-file tar archive of AppWorld data exists on Volume for sub-second H100 staging
    aw_tar = pathlib.Path("/cache/appworld_data.tar")
    if not aw_tar.exists():
        t_tar = time.perf_counter()
        subprocess.run(["tar", "-cf", str(aw_tar), "-C", str(aw_vol_root), "data"], check=True)
        cache_vol.commit()
        print(f"[prestage] Created {aw_tar} ({aw_tar.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t_tar:.2f}s", flush=True)

    # Ensure results directory exists on Volume
    pathlib.Path("/cache/results").mkdir(parents=True, exist_ok=True)
    cache_vol.commit()

    # 3. Untar AppWorld data to local /tmp NVMe before running SQLite/AppWorld!
    t2 = time.perf_counter()
    local_aw = pathlib.Path("/tmp/appworld_local")
    if local_aw.exists():
        shutil.rmtree(local_aw)
    local_aw.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(aw_tar), "-C", str(local_aw)], check=True)
    copy_s = time.perf_counter() - t2
    aw_bytes = sum(p.stat().st_size for p in (local_aw / "data").rglob("*") if p.is_file())
    print(f"[prestage] Unpacked AppWorld data ({aw_bytes / 1e6:.1f} MB) from tar to local /tmp in {copy_s:.2f}s", flush=True)

    # 4. Verify official split counts (NEVER inspecting test_normal/test_challenge contents!)
    os.environ["APPWORLD_ROOT"] = str(local_aw)
    from appworld import AppWorld, load_task_ids

    split_counts = {}
    for sp in ("train", "dev", "test_normal", "test_challenge"):
        ids = load_task_ids(sp)
        split_counts[sp] = len(ids)
    print(f"[probe] Official split counts: {split_counts}", flush=True)

    dev_ids = load_task_ids("dev")
    # Inspect family grouping convention on dev ONLY
    dev_families: dict[str, list[str]] = {}
    for tid in dev_ids:
        fam = tid.rsplit("_", 1)[0] if "_" in tid else tid
        dev_families.setdefault(fam, []).append(tid)
    fam_size_hist = {}
    for fam, members in dev_families.items():
        fam_size_hist[len(members)] = fam_size_hist.get(len(members), 0) + 1
    print(f"[probe] Dev task_id sample: {dev_ids[:6]}", flush=True)
    print(f"[probe] Dev families count={len(dev_families)}, family size histogram={fam_size_hist}", flush=True)

    # 5. Inspect real AppWorld API on dev[0] ONLY
    t_aw = time.perf_counter()
    dev0 = dev_ids[0]
    with AppWorld(task_id=dev0, experiment_name="prestage_probe", timeout_seconds=30) as world:
        task_attrs = {
            "task_id": world.task.id,
            "instruction": world.task.instruction,
            "datetime": str(getattr(world.task, "datetime", None)),
            "supervisor_keys": sorted(world.task.supervisor.keys()) if hasattr(world.task, "supervisor") and isinstance(world.task.supervisor, dict) else str(type(getattr(world.task, "supervisor", None))),
            "supervisor_repr": repr(getattr(world.task, "supervisor", None))[:300],
            "allowed_apps": list(getattr(world.task, "allowed_apps", [])) if hasattr(world.task, "allowed_apps") else None,
        }
        out_apps = str(world.execute("print(apis.api_docs.show_app_descriptions())"))
        completed_before = world.task_completed()
        out_done = str(world.execute("apis.supervisor.complete_task()"))
        completed_after = world.task_completed()
        eval_res = world.evaluate(suppress_errors=True)
        eval_info = {
            "type": type(eval_res).__name__,
            "success": bool(eval_res.success),
            "difficulty": getattr(eval_res, "difficulty", None),
            "num_tests": getattr(eval_res, "num_tests", None),
            "attrs": [a for a in dir(eval_res) if not a.startswith("_")][:30],
        }
    aw_probe_s = time.perf_counter() - t_aw
    print(f"[probe] Direct AppWorld dev[0] probe ({aw_probe_s:.2f}s):", json.dumps(task_attrs, indent=2), flush=True)
    print(f"[probe] show_app_descriptions[:300]: {out_apps[:300]!r}", flush=True)
    print(f"[probe] task_completed before={completed_before}, after={completed_after}, complete_task_out={out_done!r}", flush=True)
    print(f"[probe] eval_res: {eval_info}", flush=True)

    # 6. Test GateAudit IsolatedAppWorldPool(backend="appworld") on dev[0] & dev[1]
    from gateaudit.appworld_pool import IsolatedAppWorldPool

    pool_probe = {}
    with IsolatedAppWorldPool(num_workers=2, backend="appworld", appworld_data_root=local_aw) as pool:
        pids_before = pool.worker_pids
        (ep1, ep2), batch_ms = pool.run_episodes_parallel(
            [
                (dev_ids[0], "probe_ep1", ["print(1 + 1)", "apis.supervisor.complete_task()"]),
                (dev_ids[1], "probe_ep2", ["print(2 + 2)", "apis.supervisor.complete_task()"]),
            ],
            episode_timeout_s=60.0,
        )
        pids_after_batch = pool.worker_pids

        # Also test interactive session (step_idx is 1-based!)
        step_outs = []

        def _policy(step_idx: int, last_out: str) -> str | None:
            if step_idx > 1:
                step_outs.append(last_out)
            if step_idx == 1:
                return "x = 41 + 1\nprint(x)"
            if step_idx == 2:
                return "print(x * 2)\napis.supervisor.complete_task()"
            return None

        ep_int = pool.run_interactive_session(
            slot_index=0,
            task_id=dev_ids[0],
            experiment_name="probe_inter",
            step_callback=_policy,
            max_steps=5,
            step_timeout_s=30.0,
        )
        pids_after_int = pool.worker_pids
        pool_probe = {
            "startup_ms": round(pool.pool_startup_wall_ms, 2),
            "batch_ms": round(batch_ms, 2),
            "total_respawn_ms": round(pool.total_respawn_ms, 2),
            "pids_before": list(pids_before),
            "pids_after_batch": list(pids_after_batch),
            "pids_after_int": list(pids_after_int),
            "ep1": {
                "status": ep1.status,
                "tgc_pass": ep1.tgc_pass,
                "digest_kind": ep1.digest_kind,
                "db_clone_reset_ms": ep1.timing.db_clone_reset_ms,
                "tool_exec_ms": ep1.timing.tool_exec_ms,
                "eval_tgc_ms": ep1.timing.eval_tgc_ms,
                "error": ep1.error,
            },
            "ep2": {
                "status": ep2.status,
                "tgc_pass": ep2.tgc_pass,
                "error": ep2.error,
            },
            "ep_int": {
                "status": ep_int.status,
                "tgc_pass": ep_int.tgc_pass,
                "completed_steps": ep_int.completed_steps,
                "step_outs": [s[:120] for s in step_outs],
                "error": ep_int.error,
            },
        }
    print("[probe] IsolatedAppWorldPool(backend='appworld'):", json.dumps(pool_probe, indent=2), flush=True)

    # 7. Verify HuggingFaceChatTokenizerAdapter on REAL pinned Qwen/Qwen3-8B tokenizer
    from transformers import AutoTokenizer
    from gateaudit.harnesses import (
        HuggingFaceChatTokenizerAdapter,
        PINNED_SYSTEM_PROMPT,
        make_default_full_harnesses,
        make_default_p1_harnesses,
        HarnessContextBuilder,
    )

    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    tok_adapter = HuggingFaceChatTokenizerAdapter(hf_tok, MODEL_ID, MODEL_REVISION)
    msgs = [
        ("system", PINNED_SYSTEM_PROMPT),
        ("user", "Print hello."),
        ("assistant", "<think>\nI will print hello.\n</think>\n```python\nprint('hello')\n```"),
        ("tool", "hello"),
    ]
    txt_think, ids_think = tok_adapter.render_and_tokenize(msgs, enable_thinking=True)
    txt_nothink, ids_nothink = tok_adapter.render_and_tokenize(msgs, enable_thinking=False)
    # Test HarnessContextBuilder with real HF tokenizer on all 4 harnesses
    full_h = make_default_full_harnesses()
    p1_h = make_default_p1_harnesses()
    b0 = HarnessContextBuilder(full_h[0], dev0, task_attrs["instruction"], tok_adapter)
    rp0 = b0.prepare_next_prompt()
    tok_probe = {
        "tokenizer_id": tok_adapter.tokenizer_id,
        "template_sha256": tok_adapter.template_sha256,
        "is_mock": tok_adapter.is_mock,
        "vocab_size": len(hf_tok),
        "eos_token_id": hf_tok.eos_token_id,
        "think_len": len(ids_think),
        "nothink_len": len(ids_nothink),
        "think_tail": txt_think[-80:],
        "nothink_tail": txt_nothink[-80:],
        "dev0_initial_prompt_tokens": rp0.token_count,
        "p1_count": len(p1_h),
    }
    print("[probe] Real Qwen3-8B HuggingFaceChatTokenizerAdapter:", json.dumps(tok_probe, indent=2), flush=True)

    total_s = time.perf_counter() - t_all
    return {
        "total_s": round(total_s, 2),
        "hf_dl_s": round(hf_dl_s, 2),
        "hf_gb": round(hf_bytes / 1e9, 2),
        "aw_dl_s": round(aw_dl_s, 2),
        "aw_copy_tmp_s": round(copy_s, 2),
        "split_counts": split_counts,
        "dev_family_count": len(dev_families),
        "dev_family_size_hist": fam_size_hist,
        "dev_first_3_families": {k: dev_families[k] for k in sorted(dev_families.keys())[:3]},
        "task_attrs_dev0": task_attrs,
        "eval_info_dev0": eval_info,
        "pool_probe": pool_probe,
        "tok_probe": tok_probe,
    }


@app.local_entrypoint()
def main():
    res = prestage_and_probe.remote()
    print("\n=== PRESTAGE SUMMARY JSON ===")
    print(json.dumps(res, indent=2))
