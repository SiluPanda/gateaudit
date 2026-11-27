#!/usr/bin/env python3
"""
Build a 100% self-contained Google Colab Pro+ (`H100` / `A100` / `G4` / `L4`) notebook
(`notebooks/gateaudit_colab_a100.ipynb`) embedding the SHA-256-verified GateAudit codebase,
frozen `phase1b_dev_v3` anchor, and frozen `Stage D` calibration artifacts (~760 KiB gzipped)
so zero private-GitHub credentials are required inside Colab.

Uses:
  - Colab `{ display-mode: "form" }` on Cell 1 so the base64 payload stays cleanly collapsed.
  - `uv venv --python 3.12 /opt/sglang-venv` and `uv venv --python 3.11 /opt/appworld-venv`
    so Colab's Ubuntu 24.04 + system Python 3.13 never conflicts with SGLang or AppWorld wheels.
  - Automatic VRAM/concurrency adaptation across H100 (80GB), G4/A100 (40-96GB), and L4 (23GB).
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
    return b64, sha, len(raw)


def _md_cell(cid: str, text: str) -> dict:
    lines = [ln + "\n" for ln in text.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": lines}


def _code_cell(cid: str, code: str, *, form: bool = False) -> dict:
    lines = [ln + "\n" for ln in code.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    meta = {"cellView": "form"} if form else {}
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cid,
        "metadata": meta,
        "outputs": [],
        "source": lines,
    }


def main() -> int:
    b64_payload, bundle_sha, bundle_bytes = _build_embedded_tar_gz()

    md_intro = """# GateAudit: Closed-Loop `Stage E0 + E2 + E3` Replication (`Colab Pro+ H100 / A100 / G4 / L4`)

This self-contained notebook executes the disjoint `AppWorld dev` evaluation suite (`18` held-out tasks across `6` scenario families = `72` cells, `R0..R3`) on Google Colab Pro+:

1. **Zero Credentials Needed:** Unpacks the SHA-256-verified `GateAudit` package, `h100_driver.py`, `phase1b_dev_v3` anchor, and `Stage D` calibration directly from Cell 1.
2. **Python 3.13-Proof Isolated Runtimes:** Uses `uv` to create isolated CPython `3.12` (`/opt/sglang-venv`) and CPython `3.11` (`/opt/appworld-venv`) environments on Ubuntu 24.04.
3. **Strict Test-Split Protection:** Extracts `AppWorld v0.1.3.post1` via default-deny `prepare_verified_dev_appworld_dir` (`dev` only; `test_normal` and `test_challenge` are never materialized).
4. **Live Arms Executed on the Same GPU:** `Stage B` (isolation) + `Stage D` (SHA-256 calibration resume) + **`Stage E0`** (`72/72` reference) + **`Stage E2`** (`Atom CPPS-HC` w/ Step-8 continuation) + **`Stage E3`** (live proxy-free `Row Poll`)."""

    c1_unpack = f'''#@title Step 1: Unpack Embedded SHA-256-Verified GateAudit Bundle {{ display-mode: "form" }}
import base64, hashlib, io, pathlib, shutil, tarfile

EXPECTED_BUNDLE_SHA256 = "{bundle_sha}"
BUNDLE_B64 = "{b64_payload}"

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
'''

    c2_install = r'''# Step 2: Verify GPU & build isolated uv Python 3.12 (SGLang) + Python 3.11 (AppWorld) venvs
import os, pathlib, shutil, subprocess, sys

def _run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        print("STDOUT:", p.stdout[-2500:])
        print("STDERR:", p.stderr[-2500:])
        raise RuntimeError(f"Command failed (rc={p.returncode}): {cmd}")
    return p

gpu_out = _run(
    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"]
).stdout.strip()
print("[GPU]", gpu_out)
gpu_name, gpu_mem_s, gpu_cc_s, gpu_drv = [x.strip() for x in gpu_out.splitlines()[0].split(",")]
gpu_mem_mib = int(float(gpu_mem_s))
gpu_cc = float(gpu_cc_s)
if gpu_cc < 8.0 or gpu_mem_mib < 22000:
    raise RuntimeError(
        f"Detected {gpu_name} ({gpu_mem_mib} MiB, sm_{gpu_cc_s}); please switch Runtime -> Change runtime type -> H100 / A100 / G4 / L4!"
    )

# 1. Install uv binary via official installer (works on Ubuntu 24.04 PEP 668 without touching system pip)
uv_bin = shutil.which("uv") or "/root/.local/bin/uv"
if not pathlib.Path(uv_bin).is_file():
    _run(["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    for cand in ("/root/.local/bin/uv", "/root/.cargo/bin/uv"):
        if pathlib.Path(cand).is_file():
            uv_bin = cand
            break
print(f"[uv] Using {uv_bin}: {_run([uv_bin, '--version']).stdout.strip()}")
_run(["apt-get", "update", "-qq"])
_run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", "libnuma1", "ninja-build"])

# 2. Isolated CPython 3.12 venv for SGLang (/opt/sglang-venv)
sgl_venv = pathlib.Path("/opt/sglang-venv")
if not (sgl_venv / "bin" / "python").is_file():
    print("[SGLang venv] Creating CPython 3.12 venv & installing sglang[all] ...")
    _run([uv_bin, "venv", "--python", "3.12", str(sgl_venv)])
    try:
        _run([
            uv_bin, "pip", "install", "--python", str(sgl_venv / "bin" / "python"),
            "sglang[all]==0.5.10.post1", "huggingface_hub>=0.28.0", "hf_transfer>=0.1.9",
        ])
    except Exception:
        print("[SGLang venv] Falling back to latest compatible sglang[all] wheel for Colab CUDA ...")
        _run([
            uv_bin, "pip", "install", "--python", str(sgl_venv / "bin" / "python"),
            "sglang[all]", "huggingface_hub>=0.28.0", "hf_transfer>=0.1.9",
        ])

# 3. Isolated CPython 3.11 venv for AppWorld 0.1.3.post1 + transformers 4.51.3 (/opt/appworld-venv)
aw_venv = pathlib.Path("/opt/appworld-venv")
if not (aw_venv / "bin" / "appworld").is_file():
    print("[AppWorld venv] Creating CPython 3.11 venv & installing appworld==0.1.3.post1 ...")
    _run([uv_bin, "venv", "--python", "3.11", str(aw_venv)])
    _run([
        uv_bin, "pip", "install", "--python", str(aw_venv / "bin" / "python"),
        "appworld==0.1.3.post1", "transformers==4.51.3", "jinja2>=3.1.0", "httpx>=0.27.0,<0.28.0",
    ])
    _run([str(aw_venv / "bin" / "appworld"), "install"])

sgl_ver = _run([str(sgl_venv / "bin" / "python"), "-c", "import sglang, torch; print(sglang.__version__, torch.__version__, torch.version.cuda)"]).stdout.strip()
aw_ver = _run([str(aw_venv / "bin" / "python"), "-c", "import appworld, transformers; print(appworld.__version__, transformers.__version__)"]).stdout.strip()
print(f"[OK] Ready on {gpu_name} ({gpu_mem_mib} MiB) | sglang={sgl_ver} | appworld={aw_ver}")
'''

    c3_stage = r'''# Step 3: Stage pinned Qwen/Qwen3-8B@b968826 & extract default-deny AppWorld dev-only fixtures
import json, os, pathlib, shutil, subprocess, time

MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REV = "b968826d9c46dd6066d109eabc6255188de91218"
model_dir = pathlib.Path("/content/cache/hf/qwen3-8b-b968826")

if not (model_dir / ".verified_ok").is_file():
    t0 = time.time()
    dl_script = f"""
import hashlib, os, pathlib
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download
EXPECTED = {{
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
    "model-00001-of-00005.safetensors": "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f",
    "model-00002-of-00005.safetensors": "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282",
    "model-00003-of-00005.safetensors": "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836",
    "model-00004-of-00005.safetensors": "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a",
    "model-00005-of-00005.safetensors": "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff",
}}
mdir = pathlib.Path("{model_dir}")
mdir.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id="{MODEL_ID}", revision="{MODEL_REV}", local_dir=str(mdir))
for fn, exp in EXPECTED.items():
    h = hashlib.sha256()
    with (mdir / fn).open("rb") as fh:
        while b := fh.read(8 << 20):
            h.update(b)
    assert h.hexdigest() == exp, f"SHA mismatch on {{fn}}: {{h.hexdigest()}} != {{exp}}"
(mdir / ".verified_ok").write_text("ok\\n")
"""
    subprocess.run(["/opt/sglang-venv/bin/python", "-c", dl_script], check=True)
    print(f"[OK] Downloaded & SHA-256-verified all 9 Qwen3-8B files in {time.time() - t0:.1f}s")
else:
    print(f"[OK] Cached SHA-256-verified Qwen3-8B found at {model_dir}")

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
print(json.dumps({'extracted_files': info['extracted_files'], 'skipped_non_dev': info['skipped_non_dev_members'], 'sha256': info['extracted_content_sha256'][:16]}))
"""
    ext_out = subprocess.check_output(["/opt/appworld-venv/bin/python", "-c", extract_code], text=True).strip()
    print("[OK] Default-deny dev-only AppWorld extraction verified:", ext_out.splitlines()[-1])
finally:
    shutil.rmtree(tmp_dl, ignore_errors=True)
    tmp_tar.unlink(missing_ok=True)
'''

    c4_sglang = r'''# Step 4: Launch local deterministic SGLang server on port 30000 & verify /health + RadixCache
import json, os, pathlib, shutil, subprocess, time, urllib.request

subprocess.run(["pkill", "-9", "-f", "sglang.launch_server"], check=False)
time.sleep(2.0)

if not shutil.which("ninja") and not pathlib.Path("/opt/sglang-venv/bin/ninja").is_file():
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", "ninja-build"], check=True)

gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"], text=True
).strip().splitlines()[0]
g_name, g_mem_s, g_cc_s = [x.strip() for x in gpu_info.split(",")]
g_mem_mib = int(float(g_mem_s))
g_cc = float(g_cc_s)

# SGLang deterministic inference with RadixCache supports fa3 (sm_90) and triton (sm_80/sm_89/sm_120)
if abs(g_cc - 9.0) < 0.05:
    candidate_backends = ["fa3", "triton", "flashinfer"]
else:
    candidate_backends = ["triton", "flashinfer"]

# On RTX Blackwell (sm_120, e.g. Colab G4 RTX PRO 6000), sgl-kernel's bundled DeepGEMM targets sm_90a/sm_100a;
# setting MIN_DEEPGEMM_DIM=1000000000 routes deterministic matmul_persistent() cleanly to Triton persistent GEMM.
if g_cc >= 11.0:
    import re as _re
    for _bio in pathlib.Path("/opt/sglang-venv").rglob("batch_invariant_ops.py"):
        _bt = _bio.read_text(encoding="utf-8")
        _bt_new = _re.sub(r"^(\s*MIN_DEEPGEMM_DIM\s*(?::\s*int\s*)?=\s*)\d+", r"\g<1>1000000000", _bt, flags=_re.M)
        if _bt_new != _bt:
            _bio.write_text(_bt_new, encoding="utf-8")
            print(f"[G4 sm_120] Routed deterministic matmul_persistent() to Triton in {_bio}")

# Adapt KV pool sizing to 80GB+ (H100/G4) vs 40GB+ (A100) vs 23GB (L4)
mem_frac = "0.82" if g_mem_mib >= 70000 else ("0.85" if g_mem_mib >= 38000 else "0.85")
extra_sgl_args = ["--max-running-requests", "8", "--cuda-graph-max-bs", "8"] if g_mem_mib < 30000 else []

sgl_log = pathlib.Path("/content/sglang_server.log")
sgl_proc = None
chosen_backend = None

for attn_be in candidate_backends:
    if sgl_proc is not None and sgl_proc.poll() is None:
        sgl_proc.terminate()
        sgl_proc.wait(timeout=15)
    cmd = [
        "/opt/sglang-venv/bin/python", "-m", "sglang.launch_server",
        "--model-path", "/content/cache/hf/qwen3-8b-b968826",
        "--dtype", "bfloat16",
        "--context-length", "32768",
        "--mem-fraction-static", mem_frac,
        "--attention-backend", attn_be,
        "--host", "127.0.0.1",
        "--port", "30000",
        "--enable-deterministic-inference",
        *extra_sgl_args,
    ]
    print(f"[SGLang] Launching on {g_name} ({g_mem_mib} MiB, sm_{g_cc_s}) with backend={attn_be}, mem_frac={mem_frac} ...")
    env_sgl = dict(
        os.environ,
        SGLANG_DISABLE_CUDNN_CHECK="1",
        SGLANG_ENABLE_JIT_DEEPGEMM="0",
        PYTHONUNBUFFERED="1",
        PATH=f"/opt/sglang-venv/bin:/usr/local/cuda/bin:{os.environ.get('PATH', '')}",
    )
    fh = sgl_log.open("w", encoding="utf-8")
    sgl_proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env_sgl, start_new_session=True)
    t0 = time.time()
    healthy = False
    while time.time() - t0 < 240:
        if sgl_proc.poll() is not None:
            print(f"[SGLang] Backend {attn_be} exited (rc={sgl_proc.returncode}); tail:")
            print(sgl_log.read_text(encoding="utf-8", errors="ignore")[-1800:])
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
        print(f"[OK] SGLang healthy on port 30000 in {time.time() - t0:.1f}s (backend={chosen_backend}, pid={sgl_proc.pid})")
        break

if not chosen_backend:
    raise RuntimeError("Failed to start deterministic SGLang server; check /content/sglang_server.log")
'''

    c5_run = r'''# Step 5: Execute Complete Disjoint Stage E0 + Stage E2 (CPPS-HC) + Stage E3 (Live Row Poll) & Export Summary
import datetime, json, os, pathlib, subprocess, tarfile, time

gpu_name = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).strip().splitlines()[0].strip()
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
attempt_id = f"colab_e0_e2_e3_{stamp}"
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
    "--step-timeout-s", "1200.0",
    "--task-timeout-s", "3600.0",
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
(out_dir / "colab_replication_report.json").write_text(json.dumps(rep_report, indent=2) + "\n")

tar_out = pathlib.Path("/content/gateaudit_colab_results.tar.gz")
with tarfile.open(tar_out, "w:gz") as tf:
    tf.add(out_dir, arcname=attempt_id)

print("\n=== GATEAUDIT_COLAB_SUMMARY_BEGIN ===")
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
            _code_cell("ga-c1-unpack", c1_unpack, form=True),
            _code_cell("ga-c2-install", c2_install),
            _code_cell("ga-c3-stage", c3_stage),
            _code_cell("ga-c4-sglang", c4_sglang),
            _code_cell("ga-c5-run", c5_run),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "G4",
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
