#!/usr/bin/env python3
"""
Remote Colab Pro+ H100/A100/G4 orchestrator for GateAudit Tier-2 live GPU experiments.
Controlled via environment variable `TIER2_STAGE`:
  - `bootstrap`: unpack source, install isolated uv venvs, download pinned Qwen3-8B &
                 DeepSeek-R1-Distill-Llama-8B, extract default-deny AppWorld `dev`-only fixtures.
  - `serve_qwen`: launch deterministic SGLang server for `Qwen/Qwen3-8B@b968826` on port 30000.
  - `serve_deepseek`: launch deterministic SGLang server for `DeepSeek-R1-Distill-Llama-8B@6a6f4aa` on port 30000.
  - `t2a`: run n=3 cold replicates (Stage E0 + E2) on Qwen3-8B (M=4, 18 disjoint tasks).
  - `t2c`: run M=8 scaffolds (Stage E0 + E2) on Qwen3-8B (M=8, 18 disjoint tasks = 144 cells).
  - `t2b`: run 2nd distinct model family DeepSeek-R1-Distill-Llama-8B (M=4, 18 disjoint tasks).
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

STAGE = os.environ.get("TIER2_STAGE", "bootstrap").strip()
SRC_TAR = pathlib.Path("/content/gateaudit_tier2_src.tar.gz")
REPO_DIR = pathlib.Path("/content/gateaudit")
OUT_ROOT = pathlib.Path("/content/tier2_out")
AW_ROOT = pathlib.Path("/tmp/appworld_local")

QWEN_ID = "Qwen/Qwen3-8B"
QWEN_REV = "b968826d9c46dd6066d109eabc6255188de91218"
QWEN_DIR = pathlib.Path("/content/cache/hf/qwen3-8b-b968826")

DS_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
DS_REV = "6a6f4aa4197940add57724a7707d069478df56b1"
DS_DIR = pathlib.Path("/content/cache/hf/deepseek-r1-distill-llama-8b-6a6f4aa")

NEMO_ID = "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"
NEMO_REV = "54641c1611fcff44fa4865626462445e0a153fc7"
NEMO_DIR = pathlib.Path("/content/cache/hf/nemotron-nano-8b-54641c1")
AW_CLEAN_BACKUP = pathlib.Path("/content/cache/appworld_dev_clean_backup")


def _run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        print("STDOUT:", p.stdout[-2500:], flush=True)
        print("STDERR:", p.stderr[-2500:], flush=True)
        raise RuntimeError(f"Command failed (rc={p.returncode}): {cmd}")
    return p


def _stream(cmd, env=None):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Streamed command failed (rc={rc}): {cmd}")


def do_bootstrap() -> None:
    gpu_out = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"]
    ).stdout.strip()
    print(f"[GPU] {gpu_out}", flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "gpu_info.txt").write_text(gpu_out + "\n", encoding="utf-8")

    # Unpack latest source bundle cleanly
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    _run(["tar", "-xzf", str(SRC_TAR), "-C", str(REPO_DIR)])
    print(f"[OK] Unpacked {SRC_TAR} -> {REPO_DIR}", flush=True)

    # 1. Install uv + ninja-build + libnuma1
    uv_bin = shutil.which("uv") or "/root/.local/bin/uv"
    if not pathlib.Path(uv_bin).is_file():
        _run(["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
        for cand in ("/root/.local/bin/uv", "/root/.cargo/bin/uv"):
            if pathlib.Path(cand).is_file():
                uv_bin = cand
                break
    _run(["apt-get", "update", "-qq"])
    _run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", "libnuma1", "ninja-build"])

    # 2. SGLang Python 3.12 venv
    sgl_venv = pathlib.Path("/opt/sglang-venv")
    if not (sgl_venv / "bin" / "python").is_file():
        print("[SGLang venv] Installing sglang[all] into /opt/sglang-venv ...", flush=True)
        _run([uv_bin, "venv", "--python", "3.12", str(sgl_venv)])
        try:
            _run([
                uv_bin, "pip", "install", "--python", str(sgl_venv / "bin" / "python"),
                "sglang[all]==0.5.10.post1", "huggingface_hub>=0.28.0", "hf_transfer>=0.1.9",
            ])
        except Exception:
            _run([
                uv_bin, "pip", "install", "--python", str(sgl_venv / "bin" / "python"),
                "sglang[all]", "huggingface_hub>=0.28.0", "hf_transfer>=0.1.9",
            ])

    # 3. AppWorld Python 3.11 venv
    aw_venv = pathlib.Path("/opt/appworld-venv")
    if not (aw_venv / "bin" / "appworld").is_file():
        print("[AppWorld venv] Installing appworld==0.1.3.post1 + transformers==4.51.3 ...", flush=True)
        _run([uv_bin, "venv", "--python", "3.11", str(aw_venv)])
        _run([
            uv_bin, "pip", "install", "--python", str(aw_venv / "bin" / "python"),
            "appworld==0.1.3.post1", "transformers==4.51.3", "jinja2>=3.1.0", "httpx>=0.27.0,<0.28.0",
        ])
        _run([str(aw_venv / "bin" / "appworld"), "install"])

    sgl_ver = _run([str(sgl_venv / "bin" / "python"), "-c", "import sglang, torch; print(sglang.__version__, torch.__version__, torch.version.cuda)"]).stdout.strip()
    aw_ver = _run([str(aw_venv / "bin" / "python"), "-c", "import appworld, transformers; print(appworld.__version__, transformers.__version__)"]).stdout.strip()
    print(f"[OK] Venvs ready | sglang={sgl_ver} | appworld={aw_ver}", flush=True)

    # 4. Stage pinned Qwen3-8B
    if not (QWEN_DIR / ".verified_ok").is_file():
        t0 = time.time()
        dl_qwen = f"""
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
mdir = pathlib.Path("{QWEN_DIR}")
mdir.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id="{QWEN_ID}", revision="{QWEN_REV}", local_dir=str(mdir))
for fn, exp in EXPECTED.items():
    h = hashlib.sha256()
    with (mdir / fn).open("rb") as fh:
        while b := fh.read(8 << 20):
            h.update(b)
    assert h.hexdigest() == exp, f"SHA mismatch on {{fn}}: {{h.hexdigest()}} != {{exp}}"
(mdir / ".verified_ok").write_text("ok\\n")
"""
        _run(["/opt/sglang-venv/bin/python", "-c", dl_qwen])
        print(f"[OK] Downloaded & SHA-256 verified Qwen3-8B in {time.time()-t0:.1f}s", flush=True)

    # 5. Stage pinned DeepSeek-R1-Distill-Llama-8B (MIT, ungated, Llama-3.1 architecture)
    if not (DS_DIR / ".verified_ok").is_file():
        t0 = time.time()
        dl_ds = f"""
import hashlib, json, os, pathlib
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download
mdir = pathlib.Path("{DS_DIR}")
mdir.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id="{DS_ID}", revision="{DS_REV}", local_dir=str(mdir))
manifest = {{}}
for p in sorted(mdir.iterdir()):
    if p.is_file() and (p.suffix in (".json", ".safetensors")):
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while b := fh.read(8 << 20):
                h.update(b)
        manifest[p.name] = h.hexdigest()
(mdir / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n")
(mdir / ".verified_ok").write_text("ok\\n")
print("DeepSeek files hashed:", len(manifest))
"""
        out_ds = _run(["/opt/sglang-venv/bin/python", "-c", dl_ds]).stdout.strip()
        shutil.copy2(DS_DIR / "sha256_manifest.json", OUT_ROOT / "deepseek_llama8b_sha256_manifest.json")
        print(f"[OK] Downloaded & hashed DeepSeek-R1-Distill-Llama-8B in {time.time()-t0:.1f}s ({out_ds})", flush=True)

    # 6. Default-deny dev-only AppWorld extraction (test_normal & test_challenge NEVER materialized!)
    if not (AW_ROOT / "data" / "datasets" / "dev.txt").is_file():
        if AW_ROOT.exists():
            shutil.rmtree(AW_ROOT)
        tmp_dl = pathlib.Path("/tmp/aw_raw_dl")
        tmp_tar = pathlib.Path("/tmp/appworld_data.tar")
        try:
            if tmp_dl.exists():
                shutil.rmtree(tmp_dl)
            tmp_dl.mkdir(parents=True, exist_ok=True)
            env_dl = dict(os.environ, APPWORLD_ROOT=str(tmp_dl))
            _run(["/opt/appworld-venv/bin/appworld", "download", "data", "--root", str(tmp_dl)], env=env_dl)
            _run(["tar", "-cf", str(tmp_tar), "-C", str(tmp_dl), "data"])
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
            ext_out = _run(["/opt/appworld-venv/bin/python", "-c", extract_code]).stdout.strip()
            print("[OK] Default-deny dev-only AppWorld extraction verified:", ext_out.splitlines()[-1], flush=True)
        finally:
            shutil.rmtree(tmp_dl, ignore_errors=True)
            tmp_tar.unlink(missing_ok=True)
    print("=== BOOTSTRAP COMPLETE ===", flush=True)


def launch_sglang(model_dir: pathlib.Path, label: str) -> None:
    subprocess.run(["pkill", "-9", "-f", "sglang.launch_server"], check=False)
    time.sleep(2.5)
    gpu_info = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"]
    ).stdout.strip().splitlines()[0]
    g_name, g_mem_s, g_cc_s = [x.strip() for x in gpu_info.split(",")]
    g_mem_mib = int(float(g_mem_s))
    g_cc = float(g_cc_s)

    if abs(g_cc - 9.0) < 0.05:
        candidate_backends = ["fa3", "triton", "flashinfer"]
    else:
        candidate_backends = ["triton", "flashinfer"]

    if g_cc >= 11.0:
        for _bio in pathlib.Path("/opt/sglang-venv").rglob("batch_invariant_ops.py"):
            _bt = _bio.read_text(encoding="utf-8")
            _bt_new = re.sub(r"^(\s*MIN_DEEPGEMM_DIM\s*(?::\s*int\s*)?=\s*)\d+", r"\g<1>1000000000", _bt, flags=re.M)
            if _bt_new != _bt:
                _bio.write_text(_bt_new, encoding="utf-8")

    mem_frac = "0.82" if g_mem_mib >= 70000 else "0.85"
    sgl_log = pathlib.Path(f"/content/sglang_{label}.log")
    sgl_proc = None
    chosen = None
    for attn_be in candidate_backends:
        if sgl_proc is not None and sgl_proc.poll() is None:
            sgl_proc.terminate()
            sgl_proc.wait(timeout=15)
        cmd = [
            "/opt/sglang-venv/bin/python", "-m", "sglang.launch_server",
            "--model-path", str(model_dir),
            "--dtype", "bfloat16",
            "--context-length", "32768",
            "--mem-fraction-static", mem_frac,
            "--attention-backend", attn_be,
            "--host", "127.0.0.1",
            "--port", "30000",
            "--enable-deterministic-inference",
        ]
        print(f"[SGLang:{label}] Launching on {g_name} ({g_mem_mib} MiB, sm_{g_cc_s}) backend={attn_be} ...", flush=True)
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
                print(f"[SGLang:{label}] {attn_be} exited rc={sgl_proc.returncode}:", flush=True)
                print(sgl_log.read_text(encoding="utf-8", errors="ignore")[-1500:], flush=True)
                break
            try:
                with urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=3) as r:
                    if r.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(2.0)
        if healthy:
            chosen = attn_be
            print(f"[OK] SGLang:{label} healthy in {time.time()-t0:.1f}s (backend={chosen}, pid={sgl_proc.pid})", flush=True)
            (OUT_ROOT / f"sglang_{label}_meta.json").write_text(
                json.dumps({"gpu": g_name, "mem_mib": g_mem_mib, "sm": g_cc_s, "backend": chosen, "model_dir": str(model_dir)}, indent=2) + "\n"
            )
            break
    if not chosen:
        raise RuntimeError(f"Failed to start SGLang for {label}; inspect {sgl_log}")


def ensure_clean_appworld_dev() -> None:
    """Ensure /tmp/appworld_local matches the exact canonical dev-only SHA-256 before every experiment."""
    if not (AW_CLEAN_BACKUP / "data" / "datasets" / "dev.txt").is_file():
        if AW_CLEAN_BACKUP.exists():
            shutil.rmtree(AW_CLEAN_BACKUP)
        tmp_dl = pathlib.Path("/tmp/aw_raw_dl")
        tmp_tar = pathlib.Path("/tmp/appworld_data.tar")
        try:
            if tmp_dl.exists():
                shutil.rmtree(tmp_dl)
            tmp_dl.mkdir(parents=True, exist_ok=True)
            env_dl = dict(os.environ, APPWORLD_ROOT=str(tmp_dl))
            _run(["/opt/appworld-venv/bin/appworld", "download", "data", "--root", str(tmp_dl)], env=env_dl)
            _run(["tar", "-cf", str(tmp_tar), "-C", str(tmp_dl), "data"])
            shutil.rmtree(tmp_dl, ignore_errors=True)
            extract_code = f"""
import json, pathlib, sys
sys.path.insert(0, '/content/gateaudit')
from gateaudit.live_sglang import prepare_verified_dev_appworld_dir
from scripts.h100_driver import FROZEN_PATH_E_MANIFEST
info, r_sha = prepare_verified_dev_appworld_dir(
    pathlib.Path('/tmp/appworld_data.tar'),
    pathlib.Path('{AW_CLEAN_BACKUP}'),
    expected_dev_task_ids_sha256=FROZEN_PATH_E_MANIFEST['dev_task_ids_sha256'],
    expected_extracted_content_sha256=FROZEN_PATH_E_MANIFEST['dev_extracted_content_sha256'],
    expected_ranked_families_sha256=FROZEN_PATH_E_MANIFEST['dev_ranked_families_sha256'],
)
print(json.dumps({{'extracted_files': info['extracted_files'], 'skipped_non_dev': info['skipped_non_dev_members'], 'sha256': info['extracted_content_sha256'][:16]}}))
"""
            ext_out = _run(["/opt/appworld-venv/bin/python", "-c", extract_code]).stdout.strip()
            print("[OK] Built clean dev-only backup:", ext_out.splitlines()[-1], flush=True)
        finally:
            shutil.rmtree(tmp_dl, ignore_errors=True)
            tmp_tar.unlink(missing_ok=True)
    if AW_ROOT.exists():
        shutil.rmtree(AW_ROOT)
    shutil.copytree(AW_CLEAN_BACKUP, AW_ROOT)
    print(f"[OK] Reset {AW_ROOT} cleanly from canonical dev-only backup", flush=True)


def stage_nemotron() -> None:
    if not (NEMO_DIR / ".verified_ok").is_file():
        t0 = time.time()
        dl_nemo = f"""
import hashlib, json, os, pathlib
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download
mdir = pathlib.Path("{NEMO_DIR}")
mdir.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id="{NEMO_ID}", revision="{NEMO_REV}", local_dir=str(mdir))
manifest = {{}}
for p in sorted(mdir.iterdir()):
    if p.is_file() and (p.suffix in (".json", ".safetensors")):
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while b := fh.read(8 << 20):
                h.update(b)
        manifest[p.name] = h.hexdigest()
(mdir / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n")
(mdir / ".verified_ok").write_text("ok\\n")
print("Nemotron files hashed:", len(manifest))
"""
        out_n = _run(["/opt/sglang-venv/bin/python", "-c", dl_nemo]).stdout.strip()
        shutil.copy2(NEMO_DIR / "sha256_manifest.json", OUT_ROOT / "nemotron_llama8b_sha256_manifest.json")
        print(f"[OK] Downloaded & hashed Nemotron-Nano-8B in {time.time()-t0:.1f}s ({out_n})", flush=True)


def run_driver(exp: str, model_dir: pathlib.Path, model_id: str, model_rev: str, num_workers: int, n_repeats: int = 3, out_sub: str | None = None) -> None:
    ensure_clean_appworld_dev()
    sub = out_sub or exp
    env_aw = dict(os.environ, PYTHONPATH=str(REPO_DIR), PYTHONUNBUFFERED="1")
    cmd = [
        "/opt/appworld-venv/bin/python",
        str(REPO_DIR / "scripts" / "tier2_live_driver.py"),
        "--exp", exp,
        "--model-dir", str(model_dir),
        "--model-id", model_id,
        "--model-revision", model_rev,
        "--appworld-root", str(AW_ROOT),
        "--sglang-url", "http://127.0.0.1:30000",
        "--out-dir", str(OUT_ROOT / sub),
        "--num-workers", str(num_workers),
        "--n-repeats", str(n_repeats),
    ]
    _stream(cmd, env=env_aw)
    tar_out = OUT_ROOT / f"{sub}_results.tar.gz"
    _run(["tar", "-czf", str(tar_out), "-C", str(OUT_ROOT), sub])
    print(f"[OK] Archived {sub} results -> {tar_out}", flush=True)


if __name__ == "__main__":
    if STAGE == "bootstrap":
        do_bootstrap()
    elif STAGE == "serve_qwen":
        launch_sglang(QWEN_DIR, "qwen3")
    elif STAGE == "serve_deepseek":
        launch_sglang(DS_DIR, "deepseek_llama8b")
    elif STAGE == "serve_nemotron":
        stage_nemotron()
        launch_sglang(NEMO_DIR, "nemotron_llama8b")
    elif STAGE == "t2a":
        run_driver("t2a", QWEN_DIR, QWEN_ID, QWEN_REV, num_workers=8, n_repeats=3)
    elif STAGE == "t2c":
        run_driver("t2c", QWEN_DIR, QWEN_ID, QWEN_REV, num_workers=8, n_repeats=1)
    elif STAGE == "t2b":
        run_driver("t2b", DS_DIR, DS_ID, DS_REV, num_workers=8, n_repeats=1)
    elif STAGE == "t2b_nemotron":
        run_driver("t2b", NEMO_DIR, NEMO_ID, NEMO_REV, num_workers=8, n_repeats=1, out_sub="t2b_nemotron")
    else:
        raise SystemExit(f"Unknown TIER2_STAGE={STAGE!r}")
