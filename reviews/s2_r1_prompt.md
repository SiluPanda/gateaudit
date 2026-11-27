You are acting as a **completely blind, zero-history, brutally honest Senior Area Chair & Systems/Statistics Peer-Review Panel (Round S2-R1)** for MLSys 2028 / COLM 2027 / NeurIPS 2027, evaluating the **first real `1× NVIDIA H100 80GB HBM3` live experimental results** of the `GateAudit` project in `/Users/silupanda/.gemini/antigravity/scratch/gateaudit`.

## Strict Audit Rules
1. **ZERO HISTORY / ZERO SYCOPHANCY:** Do NOT read anything inside `reviews/` or `git log`. Evaluate solely from the current repo files (`docs/paper_spec_decaudit.md`, `gateaudit/`, `scripts/`, `tests/`) and the raw live H100 output artifacts under `runs/modal_h100/`.
2. **READ-ONLY ON REPO:** Do NOT modify, create, or delete any file inside `/Users/silupanda/.gemini/antigravity/scratch/gateaudit`. Put any temporary Python verification scripts or logs strictly under `/tmp` and run with `TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 .venv/bin/python`. Independently verify EVERY claim and number directly from the raw JSON/JSONL files under `runs/modal_h100/`.
3. **STRICT HONESTY ABOUT `test_normal`:** Confirm that NO protected `test_normal` or `test_challenge` tasks were run or leaked. All live H100 experiments so far were strictly bounded to `AppWorld dev` (`57` tasks, `19` intact 3-variant families).

## Artifacts & Raw H100 Evidence to Independently Audit
Inspect the pinned blueprint (`docs/paper_spec_decaudit.md`), the Step-2 live serving/AppWorld code (`gateaudit/live_sglang.py`, `scripts/h100_driver.py`, `scripts/modal_pilot.py`, `tests/test_live_sglang.py`), and ALL live `1× NVIDIA H100 80GB HBM3` (Modal) experimental outputs collected so far (~$15.50 spent of a $30 free credit; ~$14.50 / ~2.8–3.0 H100 hours remaining):
1. `runs/modal_h100/preflight_result.json` — H100 hardware & `sglang==0.5.10.post1` FA3 `--enable-deterministic-inference` + RadixCache preflight.
2. `runs/modal_h100/phase1a_screen_result.json` & `runs/modal_h100/phase1a_screen/` — **Phase 1a v1** (`max_generation_tokens=1024`, short zero-shot prompt): caught 8/9 tasks dying on Turn 1 inside `<think>` (0/36 TGC).
3. `runs/modal_h100/phase1a_screen_v2/` — **Phase 1a v2** (`max_generation_tokens=4096`, initial 1-shot prompt): 0% truncation, 40-step / 535K-token cold/warm/mixed determinism passed, 4/4 completed tasks `verdict=equivalent` (including 4 live C3 compactions on `0d8a4ee_1`), hit 50-min watchdog; still 0/16 TGC.
4. `runs/modal_h100/inspect_trace_result.json` — Diagnostic C0 trace inspection revealing `23cf851_3` passed TGC=1 with incremental protocol while `57c3486_1/3` passed 4/4 Spotify DB assertions and failed ONLY because `Qwen3-8B` passed stray `answer=1` to `apis.supervisor.complete_task()` on action-only tasks.
5. `runs/modal_h100/phase1a_screen_v3_result.json` & `runs/modal_h100/phase1a_screen_v3/` — **Phase 1a v3** (`max_generation_tokens=4096` + explicit action-only `complete_task()` rule, 9 tasks / 3 intact `dev` families):
   - 9/9 `verdict=equivalent` (`transcript_only_opt_out`), 0.0% thinking truncation across 979 calls, cold==warm & serial==mixed determinism on passing task `23cf851_3`, 33.3% TGC (`3/9`), `2.22×` prefix-forking wall-clock speedup (`2372.7s -> 1068.0s`, LLM calls `380 -> 222`), `92.38%` RadixCache hit rate.
6. `runs/modal_h100/phase1b_dev_v3/phase1b_full_cells.jsonl` (`228` rows), `phase1b_p1_cells.jsonl` (`228` rows), `phase1b_dev_analysis.json` — **Phase 1b Full 57-Task `AppWorld dev` Calibration (`456/456` live H100 rollouts, `0` errors, `0` timeouts, `54.5 min` total)**:
   - Full TGC (`max_steps=40, max_gen=4096, thinking=True`): `C0=15/57 (26.3%)`, `C1=15/57 (26.3%)`, `C2=15/57 (26.3%)`, `C3=16/57 (28.1%)` — **only `1/57` task (`df61dc5_3`) disagreed across `C0–C3`!**
   - P1 TGC (`no-think, max_steps=12`): `C0=10`, `C1=10`, `C2=8`, `C3=10` — `ProxyFallbackTracker` returned `decision="invoke_single_fallback"` (`all_candidates_agree_frac=0.9649`, `proxy_margin_error_rate_on_disagreements=1.0`).
   - Passing rollouts (`61/61`) all finished in `3–9` steps (`median=3`, `0/61 > 10` steps), whereas `C1` (`17.5%`), `C2` (`45.6%`), and `C3` (`26.3%`, 32 live compactions) activated primarily on long failing trajectories.
   - Real P1->Full errors (`17/57` tasks, `61/228` cells) were **`14/17` (`82.4%`) pure within-task common-offset flips**!
   - Physical costs: `89.31%` RadixCache hit rate across `14.8M` full prompt tokens, `db_clone_reset=2.69s` vs `llm_wall=72.1s` (decode-dominated, `p/m << 1`).
   - 200-seed exact offline replay: `Row/Atom CPPS` and `ALPHA` buy near-census (`225.9–228/228`) with `<=2.0%` error, while fixed-budget `PULSE-ext` / `UCB-E` suffer `32%–74%` wrong-winner rates even up to 200/228 cells!

## Required Independent Audit & Strategic Review Deliverables
Write a crisp, deeply rigorous, non-sycophantic review answering ALL FIVE questions with concrete code/data citations:

1. **Data & Step-2 Engineering Audit:**
   - Independently recompute from the raw JSONL files and verify every key metric above (flag ANY discrepancy, subtle bug, confounding factor, timing/accounting flaw, or violation of `docs/paper_spec_decaudit.md` in `live_sglang.py`, `h100_driver.py`, or `modal_pilot.py`).
   - Critically evaluate our `dev`-only iterations (`sglang 0.4.6.post5 -> 0.5.10.post1`, `max_generation_tokens 1024 -> 4096`, 1-shot AppWorld prompt refinement): are they methodologically clean before Phase-2 freeze, and what exact disclosures/fixes are required?
   - Check one subtle systems point in `phase1a_screen_v3`: remember `indep` vs `forked` were run **back-to-back** (indep first, forked second, without flushing RadixCache in between!) — quantify how much of the reported `2.22×` wall speedup in `phase1a_screen_v3` is genuine LLM-call reduction (`380 -> 222`) vs. warm RadixCache carryover from `indep` -> `forked`! (Be ruthless here!)

2. **Brutal Scientific Assessment of the Real `C0–C3` Finding (`[15, 15, 15, 16]`):**
   - What does this real `57 × 4` H100 dataset prove, and what does it **falsify** or bound in our original `docs/paper_spec_decaudit.md` thesis?
   - Specifically: why did `C0–C3` fail to separate on `Qwen3-8B` `AppWorld dev` (`margin = 1`), and why did `p/m << 1` hold under thinking-mode decode? Does this **sink** the paper, OR is there a stronger, completely honest research architecture?

3. **Head-to-Head Comparison of Next Research Paths:**
   Rigorously evaluate and rank:
   - **Path A (Two-Regime Harness Study — Keep `C0–C3` as Tight-Margin/Prefix-Forking Regime I + Add Turn-1-Distinct Agent Scaffold Roster as Separated/Common-Offset Regime II on `AppWorld dev`):** e.g., testing 4 genuinely Turn-1-distinct harnesses on `Qwen3-8B` (HarnessGrad-style prompt/planning/self-verification/tool-scaffold variants) where prefix forking CANNOT collapse Turn 1 and true TGC margins are realistic (`5–15` tasks), enabling live `CPPS-WOR` early stopping AND testing real **Common-Offset (`Lazy-Row < Atomic-Cell` even at `p/m << 1`)** + **Stage-0/Stage-1 prospective routing across BOTH regimes**!
   - **Path B (Stronger Base Model on `C0–C3` Only):** Keep `C0–C3` context managers verbatim, switch to a stronger single-H100 model (e.g., `Qwen3-14B` BF16 or `Qwen3-32B` FP8/AWQ, ~`50–70%` AppWorld TGC where passing tasks actually take `10–30` turns!) to test whether `C0–C3` genuinely separate when the base model can actually solve long-horizon tasks.
   - **Path C (Honest Realization-Boundary / Stage-0 Systems Paper on `C0–C3` Alone):** Don't add a second harness family or stronger model; instead benchmark clean cold-flushed 57-task Prefix-Forked Full vs. Independent Full + Regime B on `C0–C3` and publish a scoped negative/realization-boundary characterization.
   - **Path D (Any better alternative you propose — e.g., hybrid or alternative benchmark/model).**

4. **Concrete, Budget-Capped Next H100 Experiment Plan (<= $12 of Remaining ~$14.50 Modal Free Credit):**
   - Specify the EXACT highest-leverage next experiment(s) on `AppWorld dev` ONLY (`test_normal` strictly HELD!) that fits cleanly inside our remaining ~$14.50 Modal free credit (~2.5 H100 hours), including exact hypotheses, flush-cache timing controls (fixing any `indep -> forked` warm-cache confound!), exact success/stop gates, and what exact evidence would justify unlocking `test_normal` (and how much Phase-2 GPU budget it would then need).

5. **Honest Scores & Verdict Right Now:**
   - Current paper-acceptance readiness score (`/10`) for **COLM 2027**, **MLSys 2028**, and **NeurIPS 2027** based ONLY on what we have right now.
   - Projected score (`/10`) if your recommended next experiment succeeds cleanly on `dev` + held-out `test_normal`.
   - Top 3 remaining scientific/engineering risks that could still reject the paper if left unaddressed.
