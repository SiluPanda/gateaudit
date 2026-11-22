#!/usr/bin/env bash
# GateAudit Phase-1 Bounded Single-H100 80GB Pilot Preflight Scaffold (Step 1)
# ==============================================================================
# Preregistered Hardware & Pinning Manifest (docs/paper_spec_decaudit.md §4.4):
#   - Hardware Target: EXACTLY 1x NVIDIA H100 80GB (75,000..86,000 MiB VRAM)
#   - Base Model:      Qwen/Qwen3-8B (BF16, 144 KiB/tok unshared KV)
#   - HF Revision Pin: b968826d9c46dd6066d109eabc6255188de91218
#   - Package Pins:    appworld==0.1.3.post1 (sglang/transformers/torch strictly pinned)
#   - Serving Engine:  SGLang with FA3 + RadixCache enabled
#       * Regime A: --enable-deterministic-inference (same-oracle deterministic)
#       * Regime B: normal serving mode (matched-utility deployment comparison)
#
# IMPORTANT HONESTY NOTE (Step 1):
#   - `--max-wall-minutes` records the requested wall-clock cap; live watchdog /
#     scheduler enforcement and the live SGLang CohortExecutionBackend adapter are
#     scheduled for Step-2 H100 bring-up. `--execute` intentionally fails closed.
#   - `test_normal` is strictly held until Phase-1 dev gates pass and an approved
#     JSON Phase-2 manifest file (`phase1_dev_gate_passed: true`) is supplied.
# ==============================================================================
set -euo pipefail

readonly MODEL_ID="Qwen/Qwen3-8B"
readonly MODEL_REVISION="b968826d9c46dd6066d109eabc6255188de91218"
readonly APPWORLD_PIN="0.1.3.post1"
readonly SGLANG_PIN="0.4.6.post5"
readonly TRANSFORMERS_PIN="4.51.3"
readonly TORCH_PIN="2.6.0"

SPLIT="${GATEAUDIT_SPLIT:-dev}"
REGIME="${GATEAUDIT_REGIME:-A_same_oracle_deterministic}"
MAX_WALL_MINUTES="${GATEAUDIT_MAX_WALL_MINUTES:-60}"
SGLANG_PORT="${GATEAUDIT_SGLANG_PORT:-30000}"
CONTEXT_LENGTH="${GATEAUDIT_CONTEXT_LENGTH:-32768}"
MEM_FRACTION="${GATEAUDIT_MEM_FRACTION:-0.82}"
NUM_WORLD_WORKERS="${GATEAUDIT_WORLD_WORKERS:-8}"
PHASE2_MANIFEST_PATH="${GATEAUDIT_PHASE2_MANIFEST_PATH:-}"
SAW_DRY_RUN=0
SAW_EXECUTE=0

# Use pure printf (NO heredoc temp file needed in read-only / no-tmp sandboxes!)
usage() {
  printf '%s\n' \
    "Usage: $(basename "$0") [--dry-run | --execute] [--split dev|test_normal]" \
    "       [--regime A_same_oracle_deterministic|B_deployment_normal]" \
    "       [--max-wall-minutes 60] [--phase2-frozen-manifest <path-to-manifest.json>]" \
    "" \
    "Defaults to --dry-run (strict preflight validation + escaped command receipt; zero GPU spend)."
}

require_value() {
  if [[ "$2" -lt 2 ]]; then
    printf "ERROR: Missing value for option '%s'.\n" "$1" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) SAW_DRY_RUN=1; shift ;;
    --execute) SAW_EXECUTE=1; shift ;;
    --split) require_value "$1" "$#"; SPLIT="$2"; shift 2 ;;
    --regime) require_value "$1" "$#"; REGIME="$2"; shift 2 ;;
    --max-wall-minutes) require_value "$1" "$#"; MAX_WALL_MINUTES="$2"; shift 2 ;;
    --phase2-frozen-manifest) require_value "$1" "$#"; PHASE2_MANIFEST_PATH="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf "ERROR: Unknown argument: %s\n" "$1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$SAW_DRY_RUN" -eq 1 && "$SAW_EXECUTE" -eq 1 ]]; then
  printf "ERROR: Conflicting flags --dry-run and --execute cannot be combined.\n" >&2
  exit 2
fi
EXECUTE_MODE="$SAW_EXECUTE"

# Reject caller attempts to override immutable package pins via environment variables
for override_var in GATEAUDIT_SGLANG_PIN GATEAUDIT_TRANSFORMERS_PIN GATEAUDIT_TORCH_PIN GATEAUDIT_APPWORLD_PIN; do
  if [[ -n "${!override_var:-}" ]]; then
    printf "ERROR: Immutable package pin override via %s is prohibited.\n" "$override_var" >&2
    exit 2
  fi
done

# Strict arbitrary-precision Python validation (immune to bash 64-bit integer wrap & 0.0 mem_fraction!)
PY_BIN="python3"
if [[ -x "$(dirname "$0")/../.venv/bin/python" ]]; then
  PY_BIN="$(dirname "$0")/../.venv/bin/python"
fi

# Strict validated numeric parsing + canonical integer normalization (no 5000-zero strings emitted;
# MEM_FRACTION strictly in (0, 1) in BOTH exact Decimal AND binary64 float consumed by SGLang!)
NORM_VALS="$("$PY_BIN" -c '
from decimal import Decimal, InvalidOperation
import math, re, sys
wall_s, port_s, workers_s, ctx_s, mem_s = sys.argv[1:6]
def strict_int(s, lo, hi, name):
    if not re.fullmatch(r"\A[0-9]+\Z", s):
        sys.exit(f"ERROR: {name} must be an unsigned decimal integer, got {s!r}.")
    stripped = s.lstrip("0") or "0"
    if len(stripped) > 12:
        sys.exit(f"ERROR: {name} exceeds allowed range [{lo}, {hi}].")
    v = int(stripped)
    if not (lo <= v <= hi):
        sys.exit(f"ERROR: {name} must lie in [{lo}, {hi}], got {v}.")
    return v
w_v = strict_int(wall_s, 1, 1440, "MAX_WALL_MINUTES")
p_v = strict_int(port_s, 1024, 65535, "GATEAUDIT_SGLANG_PORT")
wk_v = strict_int(workers_s, 1, 64, "GATEAUDIT_WORLD_WORKERS")
ctx_v = strict_int(ctx_s, 1024, 131072, "GATEAUDIT_CONTEXT_LENGTH")
if not re.fullmatch(r"\A0\.[0-9]+\Z", mem_s):
    sys.exit(f"ERROR: GATEAUDIT_MEM_FRACTION must be a decimal strictly in (0, 1), got {mem_s!r}.")
try:
    mf = Decimal(mem_s)
except InvalidOperation:
    sys.exit(f"ERROR: Invalid decimal GATEAUDIT_MEM_FRACTION {mem_s!r}.")
if not (mf.is_finite() and Decimal(0) < mf < Decimal(1)):
    sys.exit(f"ERROR: GATEAUDIT_MEM_FRACTION must lie strictly in (0, 1), got {mem_s!r}.")
mf_f64 = float(mf)
if not (math.isfinite(mf_f64) and 0.0 < mf_f64 < 1.0):
    sys.exit(
        f"ERROR: GATEAUDIT_MEM_FRACTION={mem_s!r} rounds to {mf_f64!r} in binary64 "
        f"(SGLang requires strictly 0 < float(mem_fraction) < 1)."
    )
print(f"{w_v} {p_v} {wk_v} {ctx_v} {mem_s}")
' "$MAX_WALL_MINUTES" "$SGLANG_PORT" "$NUM_WORLD_WORKERS" "$CONTEXT_LENGTH" "$MEM_FRACTION")" || exit 2
read -r MAX_WALL_MINUTES SGLANG_PORT NUM_WORLD_WORKERS CONTEXT_LENGTH MEM_FRACTION <<< "$NORM_VALS"

if [[ "$SPLIT" == "test_challenge" ]]; then
  printf "ERROR: test_challenge (417 tasks) is explicitly DEFERRED in docs/paper_spec_decaudit.md.\n" >&2
  exit 3
fi

if [[ "$SPLIT" == "test_normal" ]]; then
  if [[ -z "$PHASE2_MANIFEST_PATH" || ! -f "$PHASE2_MANIFEST_PATH" ]]; then
    printf "ERROR: HOLD on protected split 'test_normal'.\n" >&2
    printf "Phase-1 dev screening & calibration MUST pass first and supply --phase2-frozen-manifest <approved-manifest.json>.\n" >&2
    exit 3
  fi
  "$PY_BIN" -c '
import hashlib, json, re, sys
path = sys.argv[1]
def reject_const(c):
    raise ValueError(f"Non-standard JSON constant {c!r} is forbidden in Phase-2 manifest.")
def reject_dups(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key {k!r} in Phase-2 manifest.")
        obj[k] = v
    return obj
try:
    data = json.loads(
        open(path, "r", encoding="utf-8").read(),
        parse_constant=reject_const,
        object_pairs_hook=reject_dups,
    )
except Exception as exc:
    sys.exit(f"ERROR: Invalid strict JSON Phase-2 manifest: {exc}")
if not isinstance(data, dict):
    sys.exit("ERROR: Phase-2 manifest must be a JSON object.")
allowed_keys = {
    "split",
    "phase1_dev_gate_passed",
    "export_trajectories",
    "dev_screen_manifest_sha256",
    "harness_roster_sha256",
    "selector_model_sha256",
    "manifest_sha256",
}
extra = set(data.keys()) - allowed_keys
missing = allowed_keys - set(data.keys())
if extra or missing:
    sys.exit(f"ERROR: Phase-2 manifest schema mismatch (extra={sorted(extra)}, missing={sorted(missing)}).")
if data.get("phase1_dev_gate_passed") is not True:
    sys.exit("ERROR: Phase-2 manifest does not certify phase1_dev_gate_passed=true.")
if data.get("split") != "test_normal":
    sys.exit("ERROR: Phase-2 manifest split must equal test_normal.")
if data.get("export_trajectories") is not False:
    sys.exit("ERROR: Phase-2 manifest must explicitly set export_trajectories=false.")
for req_sha in ("dev_screen_manifest_sha256", "harness_roster_sha256", "selector_model_sha256", "manifest_sha256"):
    val = data.get(req_sha, "")
    if type(val) is not str or not re.fullmatch(r"\A[0-9a-f]{64}\Z", val):
        sys.exit(f"ERROR: Phase-2 manifest missing required 64-hex {req_sha}.")
body = {k: v for k, v in data.items() if k != "manifest_sha256"}
expected = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
if data["manifest_sha256"] != expected:
    sys.exit("ERROR: Phase-2 manifest SHA-256 mismatch.")
print("Verified Phase-2 manifest SHA-256:", data["manifest_sha256"])
' "$PHASE2_MANIFEST_PATH" || exit 3
  printf "COMPLIANCE NOTICE: Frozen Phase-2 manifest structure verified for test_normal; trajectory export disabled.\n"
elif [[ "$SPLIT" != "dev" ]]; then
  printf "ERROR: Unsupported split '%s'. Allowed: dev (Phase 1) or test_normal (Phase 2 with approved manifest).\n" "$SPLIT" >&2
  exit 2
fi

SGLANG_CMD=(
  python3 -m sglang.launch_server
  --model-path "${MODEL_ID}"
  --revision "${MODEL_REVISION}"
  --dtype bfloat16
  --context-length "${CONTEXT_LENGTH}"
  --mem-fraction-static "${MEM_FRACTION}"
  --attention-backend fa3
  --port "${SGLANG_PORT}"
  --host 127.0.0.1
)

if [[ "$REGIME" == "A_same_oracle_deterministic" ]]; then
  SGLANG_CMD+=(--enable-deterministic-inference)
elif [[ "$REGIME" != "B_deployment_normal" ]]; then
  printf "ERROR: Unknown regime '%s'.\n" "$REGIME" >&2
  exit 2
fi

printf "=== GateAudit H100 Pilot Preflight ===\n"
printf "  Model:              %s @ %s\n" "${MODEL_ID}" "${MODEL_REVISION}"
printf "  Immutable Pins:     appworld==%s, sglang==%s, transformers==%s, torch==%s\n" "${APPWORLD_PIN}" "${SGLANG_PIN}" "${TRANSFORMERS_PIN}" "${TORCH_PIN}"
printf "  Split:              %s\n" "${SPLIT}"
printf "  Regime:             %s\n" "${REGIME}"
printf "  Requested Wall Cap: %s minutes (requested cap; live watchdog enforcement wired in Step 2)\n" "${MAX_WALL_MINUTES}"
printf "  World Workers:      %s isolated subprocesses\n" "${NUM_WORLD_WORKERS}"
printf "  Escaped Command:    "
printf "%q " "${SGLANG_CMD[@]}"
printf "\n"

if [[ "$EXECUTE_MODE" -eq 0 ]]; then
  printf "DRY-RUN MODE: Preflight checks passed. No GPU server or benchmark jobs were launched.\n"
  exit 0
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  printf "ERROR: nvidia-smi not found; refusing --execute on non-GPU host.\n" >&2
  exit 4
fi
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits)"
"$PY_BIN" -c '
import re, sys
lines = [ln.strip() for ln in sys.argv[1].splitlines() if ln.strip()]
if len(lines) != 1:
    sys.exit(f"ERROR: Preregistered hardware target is EXACTLY 1 GPU, detected {len(lines)}.")
name, mem_str = [p.strip() for p in lines[0].split(",", 1)]
mem_mib = int(mem_str)
if not re.fullmatch(r"\ANVIDIA H100(?: 80GB HBM3| PCIe| SXM5 80GB)?\Z", name) or not (75000 <= mem_mib <= 86000):
    sys.exit(f"ERROR: Expected 1x NVIDIA H100 80GB (75000..86000 MiB), detected {name!r} ({mem_mib} MiB).")
print(f"Verified single GPU 0: {name} ({mem_mib} MiB)")
' "$GPU_INFO" || exit 4

if [[ -z "${APPWORLD_ROOT:-}" || ! -d "${APPWORLD_ROOT}" ]]; then
  printf "ERROR: APPWORLD_ROOT must point to an existing downloaded AppWorld data directory.\n" >&2
  exit 4
fi

"$PY_BIN" -c '
import importlib.metadata as md, sys
pins = dict(zip(("appworld", "sglang", "transformers", "torch"), sys.argv[1:5]))
for pkg, expected in pins.items():
    got = md.version(pkg)
    if got != expected:
        sys.exit(f"ERROR: Expected {pkg}=={expected}, found {got}.")
print("Verified exact immutable Python stack:", pins)
' "$APPWORLD_PIN" "$SGLANG_PIN" "$TRANSFORMERS_PIN" "$TORCH_PIN" || exit 4

printf "ERROR: Live SGLang CohortExecutionBackend adapter and wall-cap watchdog supervisor are scheduled for Step-2 H100 bring-up.\n" >&2
printf "       This Step-1 scaffold intentionally fails closed rather than launching an uncapped job or fabricating live GPU metrics.\n" >&2
exit 5
