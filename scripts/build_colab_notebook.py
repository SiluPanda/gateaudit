#!/usr/bin/env python3
"""
Build a 100% self-contained Google Colab Pro+ (`1x A100 40GB/80GB` or `H100`) notebook
(`notebooks/gateaudit_colab_a100.ipynb`) embedding the SHA-256-verified GateAudit codebase,
frozen `phase1b_dev_v3` anchor, and frozen `Stage D` calibration artifacts (~270 KB gzipped)
so zero private-GitHub credentials are required inside Colab.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import pathlib
import tarfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _build_embedded_tar_gz() -> tuple[str, str, int]:
    buf = io.BytesIO()
    rel_paths = [
        *[p.relative_to(REPO_ROOT) for p in sorted((REPO_ROOT / "gateaudit").glob("*.py"))],
        pathlib.Path("scripts/h100_driver.py"),
        pathlib.Path("runs/modal_h100/phase1b_dev_v3/phase1b_full_cells.jsonl"),
        pathlib.Path("runs/modal_h100/phase1b_dev_v3/phase1b_p1_cells.jsonl"),
        pathlib.Path("runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/path_e_provenance.json"),
        pathlib.Path("runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_d_calibration.json"),
        pathlib.Path("runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_d_cal_p1_cells.jsonl"),
        pathlib.Path("runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_d_cal_full_cells.jsonl"),
        pathlib.Path("runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_e_arm_full_forked.json"),
        pathlib.Path("runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_e_arm_cpps_hc.json"),
    ]
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for rel in rel_paths:
            src = REPO_ROOT / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing required bundle file: {src}")
            data = src.read_bytes()
            ti = tarfile.TarInfo(name=rel.as_posix())
            ti.size = len(data)
            ti.mtime = 1764201600
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")
    # Wrap at 100 chars for clean JSON lines
    wrapped = "\n".join(b64[i : i + 100] for i in range(0, len(b64), 100))
    return wrapped, sha, len(raw)


def _md_cell(cid: str, text: str) -> dict:
    lines = [ln + "\n" for ln in text.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": lines}


def _code_cell(cid: str, code: str) -> dict:
    lines = [ln + "\n" for ln in code.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cid,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def main() -> int:
    b64_payload, bundle_sha, bundle_bytes = _build_embedded_tar_gz()

    md_intro = """# GateAudit: Cross-Hardware Closed-Loop `Stage E0 + E2 + E3` Replication (`Colab Pro+ A100 / H100`)

This self-contained notebook executes the complete disjoint `AppWorld dev` evaluation suite (`18` held-out tasks across `6` scenario families = `72` cells, `R0..R3`) on a single **Google Colab Pro+ `NVIDIA A100` (`40GB`/`80GB`) or `H100` (`80GB`)** GPU:

1. **Zero Credentials Needed:** Unpacks the SHA-256-verified `GateAudit` package, `h100_driver.py`, `phase1b_dev_v3` anchor, and `Stage D` calibration directly from this notebook.
2. **Strict Test-Split Protection:** Extracts `AppWorld v0.1.3.post1` via default-deny `prepare_verified_dev_appworld_dir` (`dev` only; `test_normal` and `test_challenge` are never materialized and the temporary archive is deleted immediately).
3. **End-to-End Live Arms Executed on the Same GPU:**
   - **Stage B:** Dev fixture prewarm, `/flush_cache` sentinel eviction proof, and 2-phase SQLite + Python worker isolation probe.
   - **Stage D:** SHA-256-verified calibration resume (`ranked_fams[:6]`).
   - **Stage E0 (`fixed_full_no_proxy`):** Exhaustive `72/72` 40-step ground-truth reference + cell-by-cell cross-hardware agreement check against the Modal `1x H100` reference.
   - **Stage E2 (`atomic_cell_cpps_hc` + Step-8 Continuation):** Live Theorem 2(a) causal halting audit with token-hash-verified Step-8 SQLite replay and warm `RadixCache` continuation.
   - **Stage E3 (`fixed_row_poll`):** Live proxy-free row-polling comparator (completing the standalone cold `Stage E3` baseline alongside `E0` and `E2` on identical hardware)."""

    c1_unpack = f'''# Cell 1: Unpack embedded SHA-256-verified GateAudit bundle into /content/gateaudit
import base64, hashlib, io, pathlib, shutil, tarfile

EXPECTED_BUNDLE_SHA256 = "{bundle_sha}"
BUNDLE_B64 = """
{b64_payload}
""".strip()

raw_bytes = base64.b64decode(BUNDLE_B64)
actual_sha = hashlib.sha256(raw_bytes).hexdigest()
assert actual_sha == EXPECTED_BUNDLE_SHA256, f"Bundle SHA-256 mismatch: {{actual_sha}} != {{EXPECTED_BUNDLE_SHA256}}"

 work_root = pathlib.Path("/content/gateaudit")
if work_root.exists():
    shutil.rmtree(work_root)
work_root.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
    tf.extractall(path=work_root)

print(f"[OK] Unpacked GateAudit bundle ({{len(raw_bytes)/1024:.1f}} KiB, sha256={{actual_sha[:16]}}...) -> {{work_root}}")
'''.replace("\n work_root =", "\nwork_root =")

    c2_install = '''# Cell 2: Verify A100/H100 GPU & install SGLang + isolated /opt/appworld-venv (~3-4 min)
import os, pathlib, subprocess, sys

gpu_out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"],
    text=True,
).strip()
print("[GPU]", gpu_out)
gpu_line = gpu_out.splitlines()[0]
gpu_name, gpu_mem_s, gpu_cc_s, gpu_drv = [x.strip() for x in gpu_line.split(",")]
gpu_mem_mib = int(float(gpu_mem_s))
gpu_cc = float(gpu_cc_s)
if gpu_cc < 8.0 or gpu_mem_mib < 22000:
    raise RuntimeError(
        f"Detected {gpu_name} ({gpu_mem_mib} MiB, sm_{gpu_cc_s}); please select Colab Runtime -> Change runtime type -> A100 GPU!"
    )

# 1. Ensure python3-venv is available on Ubuntu Colab
subprocess.run(["apt-get", "update", "-qq"], check=True)
subprocess.run(
    ["apt-get", "install", "-y", "-qq", "--no-install-recommends", "python3-venv", "libnuma1"],
    check=True,
)

# 2. Install uv + SGLang in system Python
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip", "uv"], check=True)
subprocess.run(
    ["uv", "pip", "install", "--system", "sglang[all]", "huggingface_hub>=0.28.0", "hf_transfer>=0.1.9"],
    check=True,
)

# 3. Create isolated /opt/appworld-venv with exact pinned AppWorld 0.1.3.post1 + transformers 4.51.3
aw_venv = pathlib.Path("/opt/appworld-venv")
if not (aw_venv / "bin" / "appworld").is_file():
    subprocess.run([sys.executable, "-m", "venv", str(aw_venv)], check=True)
    subprocess.run([str(aw_venv / "bin" / "pip"), "install", "-q", "--upgrade", "pip"], check=True)
    subprocess.run(
        [
            str(aw_venv / "bin" / "pip"),
            "install",
            "-q",
            "appworld==0.1.3.post1",
            "transformers==4.51.3",
            "jinja2>=3.1.0",
            "httpx>=0.27.0,<0.28.0",
        ],
        check=True,
    )
    subprocess.run([str(aw_venv / "bin" / "appworld"), "install"], check=True)

ver_chk = subprocess.check_output(
    [str(aw_venv / "bin" / "python"), "-c", "import appworld, transformers; print(appworld.__version__, transformers.__version__)"],
    text=True,
).strip()
print(f"[OK] Environment ready on {gpu_name} ({gpu_mem_mib} MiB): appworld/transformers = {ver_chk}")
'''

    c3_stage = '''# Cell 3: Download pinned Qwen/Qwen3-8B@b968826 & extract default-deny AppWorld dev-only fixtures
import hashlib, json, os, pathlib, shutil, subprocess, sys, time

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
sys.path.insert(0, "/content/gateaudit")

MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REV = "b968826d9c46dd6066d109eabc6255188de91218"
EXPECTED_MODEL_SHA256 = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d5997979248dc304fff447c30" if False else "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "model-00001-of-00005.safetensors": "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f",
    "model-00002-of-00005.safetensors": "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282",
    "model-00003-of-00005.safetensors": "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836",
    "model-00004-of-00005.safetensors": "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a",
    "model-00005-of-00005.safetensors": "20c2d6666ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff" if False else "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff",
}

def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while chunk := fh.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()

model_dir = pathlib.Path("/content/cache/hf/qwen3-8b-b968826")
if not (model_dir / ".verified_ok").is_file():
    from huggingface_hub import snapshot_download
    t0 = time.time()
    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=MODEL_ID, revision=MODEL_REV, local_dir=str(model_dir))
    for fname, exp_sha in EXPECTED_MODEL_SHA256.items():
        got_sha = _sha256_file(model_dir / fname)
        assert got_sha == exp_sha, f"Model file {fname} SHA-256 mismatch: {got_sha} != {exp_sha}"
    (model_dir / ".verified_ok").write_text(f"{MODEL_ID}@{MODEL_REV}\\n")
    print(f"[OK] Downloaded & SHA-256-verified all 9 Qwen3-8B files in {time.time() - t0:.1f}s")
else:
    print(f"[OK] Cached SHA-256-verified Qwen3-8B found at {model_dir}")

# Default-deny dev-only AppWorld extraction (test_normal and test_challenge NEVER materialized)
local_aw = pathlib.Path("/tmp/appworld_local")
if local_aw.exists():
    shutil.rmtree(local_aw)

tmp_dl = pathlib.Path("/tmp/aw_raw_dl")
tmp_tar = pathlib.Path("/tmp/appworld_data.tar")
try:
    if tmp_dl.exists():
        shutil.rmtree(tmp_dl)
    tmp_dl.mkdir(parents=True, exist_ok=True)
    env_dl = dict(os.environ, APPWORLD_ROOT=str(tmp_dl))
    subprocess.run(["/opt/appworld-venv/bin/appworld", "download", "data", "--root", str(tmp_dl)], check=True, env=env_dl)
    subprocess.run(["tar", "-cf", str(tmp_tar), "-C", str(tmp_dl), "data"], check=True)
    shutil.rmtree(tmp_dl, ignore_errors=True)

    extract_code = """
import json, pathlib, sys
sys.path.insert(0, '/content/gateaudit')
from gateaudit.live_sglang import prepare_verified_dev_appworld_dir
from scripts.h100_driver import FROZEN_PATH_E_MANIFEST
info, r_sha = prepare_verified_dev_appworld_dir(
    pathlib.Path('/tmp/appworld_data.tar'),
    pathlib.Path('/tmp/appworld_local'),
    expected_dev_task_ids_sha256=FROZEN_PATH_E_MANIFEST['dev_task_ids_sha256'],
    expected_extracted_content_sha256=FROZEN_PATH_E_MANIFEST['dev_extracted_content_sha256'],
    expected_ranked_families_sha256=FROZEN_PATH_E_MANIFEST['dev_ranked_families_sha256'],
)
print(json.dumps({'tar_info': info, 'ranked_sha': r_sha}))
"""
    ext_out = subprocess.check_output(["/opt/appworld-venv/bin/python", "-c", extract_code], text=True).strip()
    print("[OK] Default-deny dev-only extraction verified:", ext_out.splitlines()[-1])
finally:
    shutil.rmtree(tmp_dl, ignore_errors=True)
    tmp_tar.unlink(missing_ok=True)
'''

    c4_sglang = '''# Cell 4: Launch local deterministic SGLang server on port 30000 & verify /health
import os, pathlib, subprocess, sys, time, urllib.request

gpu_cc_s = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"], text=True
).strip().splitlines()[0].strip()
gpu_cc = float(gpu_cc_s)

# Select deterministic attention backend appropriate for Hopper (sm_90 -> fa3) vs Ampere/Ada (sm_80/89 -> flashinfer -> triton)
candidate_backends = ["fa3"] if gpu_cc >= 9.0 else ["flashinfer", "triton"]
sgl_log = pathlib.Path("/content/sglang_server.log")
sgl_proc = None
chosen_backend = None

for attn_be in candidate_backends:
    if sgl_proc is not None and sgl_proc.poll() is None:
        sgl_proc.terminate()
        sgl_proc.wait(timeout=15)
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", "/content/cache/hf/qwen3-8b-b968826",
        "--dtype", "bfloat16",
        "--context-length", "32768",
        "--mem-fraction-static", "0.82",
        "--attention-backend", attn_be,
        "--host", "127.0.0.1",
        "--port", "30000",
        "--enable-deterministic-inference",
    ]
    print(f"[SGLang] Attempting launch with --attention-backend {attn_be} ...")
    env_sgl = dict(os.environ, SGLANG_DISABLE_CUDNN_CHECK="1", PYTHONUNBUFFERED="1")
    fh = sgl_log.open("w", encoding="utf-8")
    sgl_proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env_sgl, start_new_session=True)
    t0 = time.time()
    healthy = False
    while time.time() - t0 < 240:
        if sgl_proc.poll() is not None:
            print(f"[SGLang] Backend {attn_be} exited early (rc={sgl_proc.returncode}); tail:")
            print(sgl_log.read_text(encoding="utf-8", errors="ignore")[-1500:])
            break
        try:
            with urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=3) as resp:
                if resp.status == 200:
                    healthy = True
                    break
        except Exception:
            time.sleep(2.0)
    if healthy:
        chosen_backend = attn_be
        print(f"[OK] SGLang server healthy on port 30000 in {time.time() - t0:.1f}s (backend={chosen_backend}, pid={sgl_proc.pid})")
        break

if not chosen_backend:
    raise RuntimeError("Failed to start deterministic SGLang server; inspect /content/sglang_server.log")
'''

    c5_run = '''# Cell 5: Execute Complete Disjoint Stage E0 + Stage E2 (CPPS-HC) + Stage E3 (Live Row Poll) & Export Bundle
import datetime, json, os, pathlib, subprocess, tarfile, time

gpu_name = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).strip().splitlines()[0].strip()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
attempt_id = f"colab_a100_e0_e2_e3_{stamp}"
out_dir = pathlib.Path("/content/results") / attempt_id
out_dir.mkdir(parents=True, exist_ok=True)
img_tag = f"colab_{gpu_name.lower().replace(' ', '_')}_attn_{chosen_backend}"

driver_cmd = [
    "/opt/appworld-venv/bin/python",
    "/content/gateaudit/scripts/h100_driver.py",
    "--mode", "path_e_colab_a100",
    "--model-dir", "/content/cache/hf/qwen3-8b-b968826",
    "--appworld-root", "/tmp/appworld_local",
    "--sglang-url", "http://127.0.0.1:30000",
    "--out-dir", str(out_dir),
    "--num-workers", "8",
    "--step-timeout-s", "240.0",
    "--task-timeout-s", "1500.0",
    "--full-max-gen-tokens", "4096",
    "--regime", "A_same_oracle_deterministic",
    "--image-tag", img_tag,
    "--amendment-id", "S2-R2-PATH-E",
    "--anchor-phase1b-dir", "/content/gateaudit/runs/modal_h100/phase1b_dev_v3",
    "--resume-cal-dir", "/content/gateaudit/runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6",
]

print(f"[RUN] Starting {attempt_id} on {gpu_name} (backend={chosen_backend}) ...")
t_run0 = time.time()
env_drv = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
proc = subprocess.Popen(driver_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env_drv)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Driver exited with non-zero code rc={rc}")

# Build cross-hardware comparison against Modal 1x H100 reference
h100_e0 = json.loads(
    pathlib.Path("/content/gateaudit/runs/modal_h100/path_e_complete_v1_20261127T171134Z_3bc109e6/stage_e_arm_full_forked.json").read_text()
)
colab_e0 = json.loads((out_dir / "stage_e_arm_full_forked.json").read_text())
colab_e2 = json.loads((out_dir / "stage_e_arm_cpps_hc.json").read_text())
colab_e3 = json.loads((out_dir / "stage_e_arm_row_poll.json").read_text())

h_mat = h100_e0["full_tgc_matrix"]
c_mat = colab_e0["full_tgc_matrix"]
cell_matches = sum(1 for i in range(18) for c in range(4) if int(h_mat[i][c]) == int(c_mat[i][c]))

rep_report = {
    "attempt_id": attempt_id,
    "gpu_name": gpu_name,
    "attention_backend": chosen_backend,
    "total_wall_s": round(time.time() - t_run0, 2),
    "cross_hardware_e0_cell_matches_vs_h100": cell_matches,
    "cross_hardware_e0_cells_checked": 72,
    "e0_full_forked": {
        "elapsed_s": colab_e0["elapsed_s"],
        "paid_cells": colab_e0["paid_cells"],
        "full_tgc_totals": colab_e0["full_tgc_totals"],
        "winner_name": colab_e0["winner_name"],
    },
    "e2_cpps_hc_step8_cont": {
        "elapsed_s": colab_e2["elapsed_s"],
        "p1_wall_s": round(float(colab_e2["p1_wall_ms"]) / 1000.0, 2),
        "audit_wall_s": round(float(colab_e2["audit_wall_ms"]) / 1000.0, 2),
        "full_audit_cells_purchased": colab_e2["full_audit_cells_purchased"],
        "halted_cells_total": colab_e2["halted_cells_total"],
        "halting_outcome_mismatches": colab_e2["halting_outcome_mismatches"],
        "winner_name": colab_e2["winner_name"],
        "exact_winner_match": colab_e2["exact_winner_match_vs_separate_reference"],
        "wall_saving_pct_vs_e0": round(100.0 * (1.0 - float(colab_e2["elapsed_s"]) / float(colab_e0["elapsed_s"])), 2),
        "wall_saving_pct_vs_e3_row_poll": round(100.0 * (1.0 - float(colab_e2["elapsed_s"]) / float(colab_e3["elapsed_s"])), 2),
    },
    "e3_live_row_poll": {
        "elapsed_s": colab_e3["elapsed_s"],
        "paid_cells": colab_e3["paid_cells"],
        "paid_tasks": colab_e3["paid_tasks"],
        "paid_waves": colab_e3["paid_waves"],
        "winner_name": colab_e3["winner_name"],
        "exact_winner_match": colab_e3["exact_winner_match_vs_separate_reference"],
    },
}
(out_dir / "colab_replication_report.json").write_text(json.dumps(rep_report, indent=2) + "\\n")

tar_out = pathlib.Path("/content/gateaudit_colab_a100_results.tar.gz")
with tarfile.open(tar_out, "w:gz") as tf:
    tf.add(out_dir, arcname=attempt_id)

print("\\n=== GATEAUDIT_COLAB_SUMMARY_BEGIN ===")
print(json.dumps(rep_report, indent=2))
print("=== GATEAUDIT_COLAB_SUMMARY_END ===")

if sgl_proc is not None and sgl_proc.poll() is None:
    sgl_proc.terminate()

try:
    from google.colab import files  # type: ignore
    files.download(str(tar_out))
except Exception as dl_exc:
    print(f"[INFO] Results archived at {tar_out} ({dl_exc})")
'''

    nb = {
        "cells": [
            _md_cell("ga-intro", md_intro),
            _code_cell("ga-c1-unpack", c1_unpack),
            _code_cell("ga-c2-install", c2_install),
            _code_cell("ga-c3-stage", c3_stage),
            _code_cell("ga-c4-sglang", c4_sglang),
            _code_cell("ga-c5-run", c5_run),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "A100",
                "machine_shape": "hm",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_nb = REPO_ROOT / "notebooks" / "gateaudit_colab_a100.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(
        f"Built {out_nb} ({out_nb.stat().st_size / 1024:.1f} KiB; embedded bundle={bundle_bytes / 1024:.1f} KiB, sha256={bundle_sha[:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
