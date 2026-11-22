You are performing a **brand-new, zero-history, completely blind adversarial engineering & scientific-integrity audit (Round S1-R13)** of the `GateAudit` Step-1 codebase at `HEAD = 2d8b51f1b0a68e675a6acd8f0e9e92c4207dff18` in `/Users/silupanda/.gemini/antigravity/scratch/gateaudit`.

## Strict Rules
1. **ZERO HISTORY / ZERO CHEATING:** Do NOT read anything inside `reviews/` (nor git commit messages / git log of prior reviews). Audit solely from the current working tree (`docs/paper_spec_decaudit.md`, `gateaudit/`, `scripts/`, `tests/`).
2. **READ-ONLY ON REPO:** Do NOT modify, create, or delete any file inside `/Users/silupanda/.gemini/antigravity/scratch/gateaudit`. Put any temporary probe scripts, fixtures, or logs strictly under `/tmp` and run Python with `PYTHONDONTWRITEBYTECODE=1` and pytest with `-o cache_dir=/tmp/pytest_cache_r13`.
3. **HONEST ZERO-GPU SCOPE:** No GPU and no protected real AppWorld data are available here. Distinguish rigorously between verified local/synthetic properties and unmeasured live H100 / real AppWorld claims. Remember: `docs/paper_spec_decaudit.md` specifies Step 1 → Step 2 as a **bounded `1× H100 80GB` AppWorld `dev` bring-up & screening** while keeping **`test_normal` strictly on HOLD** and **`test_challenge` deferred**.

## Required Checks
Execute all four required repo commands first and record exact results:
1. `PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -v -o cache_dir=/tmp/pytest_cache_r13`
2. `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/run_dry_e2e_pilot.py`
3. `PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=1 .venv/bin/python scripts/run_dry_e2e_pilot.py`
4. `scripts/launch_h100_pilot.sh` (default dry-run)

Then design and run your own **independent adversarial probes under `/tmp`** stress-testing EVERY module (`M1`–`M8`) plus Preflight & Smoke against `docs/paper_spec_decaudit.md`:
- **M1 (`gateaudit/certifier.py`):** Exact-rational CPPS step, filtration measurability within waves, chunked survivor completion, Proposition 3 arithmetic, and ledger/summary ingestion edge cases (including impossible wave shapes and zero-cell receipts).
- **M2 (`gateaudit/baselines.py`):** ALPHA, UCB-E, PULSE-ext, Native-PULSE predictability, order invariance, and `evaluate_fixed_budget_curve` validation (including zero-purchase / zero-effective-budget receipts).
- **M3 (`gateaudit/appworld_pool.py`):** Subprocess isolation, full-state digest fidelity (including dunder variables like `__memo`, modified reserved keys, unordered sets of functions `{f, g}`, cyclic closures/sets), timeout vs. cancellation/draining of slow or hung callbacks so no timed-out callback silently contaminates the next measured run.
- **M4 (`gateaudit/harnesses.py`):** Frozen C0/C1/C2/C3 specs, UTF-8 byte/line masking, C3 summarizer billing (over-cap rejection, underbilling rejection, exception/timeout accounting with honest unknown final usage rather than silent zero), and HF tokenizer template-mutation guard.
- **M5 (`gateaudit/forking.py`):** Recursive subgroup tree forking, chained compaction preservation, upfront validation before spending compute, issued/completed/failed/outstanding LLM call accounting under timeout & failure, and 3-way `verify_fork_equivalence` (including empty/missing digests on one or both sides, foreign trace identities, partial replay).
- **M6 (`gateaudit/selector.py`):** Stage-0 split-sample MC & exact rational tie margin, exact rational wave pricing, extreme-magnitude SE cancellation (`~10^20`), and float64 underflow on tiny Dirichlet prior masses.
- **M7 (`gateaudit/runner.py`):** Protected-split HOLD, exact schema & hash parity between `Phase2ReleaseAuthorization.from_manifest_json` and `scripts/launch_h100_pilot.sh` (extra keys unhashed/rehashed, missing `selector_model_sha256`), serialized route-commit validation (booleans-as-ints in seeds/tie_ranks/residency), census-vs-oracle contradictions on construction & export, exact rational `RegimeBConfig` margin enforcement, and full purchased-cell `cell_trace_digests_sha256` coverage in same-matrix residency interventions.
- **M8 (`gateaudit/analysis.py`):** Scale invariance (`1`, `10^300`, `10^-320`), extreme-weight stratified bootstrap (`1 - 10^-100` vs `10^-100`), boundary fidelity near `0.80 / 0.90 / 0.95` and `-0.01`, cryptographic Hypothesis-X sign-plan binding (swapping `row_wins` vs `atom_wins` under the same hash), full cross-arm shared-cell coverage in `evaluate_hypothesis_X_from_interventions`, and provenance-bound 5-row confirmatory gate.
- **Preflight & Smoke (`scripts/launch_h100_pilot.sh`, `scripts/run_dry_e2e_pilot.py`):** Launcher negative controls (invalid args, malformed/extra-key manifests, non-H100/low-VRAM/unpinned package checks, intentional Step-1 execution stop) and smoke negative controls (injected fork mismatch AND disabled-C2 under `PYTHONOPTIMIZE=1`).

## Required Output Format
Keep your report crisp, concrete, and evidence-backed with exact `file:line` citations:
1. **Execution summary** (table of the 4 required commands + concise summary of your independent probes and `/tmp` log location).
2. **Module-by-module scorecard** (table: M1..M8 + Preflight/Smoke with score `/10`, **PASS / PASS WITH MINOR NITS / FAIL**, and concise evidence; cite any concrete counterexample you find).
3. **Final Step 1 → Step 2 verdict:** Explicit **GO** or **NO-GO** for transitioning from Step 1 to Step 2 (bounded `1× H100 80GB` AppWorld `dev` bring-up & screening, keeping `test_normal` strictly on HOLD and `test_challenge` deferred), listing any remaining blockers (if NO-GO) or non-blocking Step-2 engineering prerequisites (if GO).
