# arXiv Submission Metadata — GateAudit

Ready-to-paste fields for the arXiv submission form (`https://arxiv.org/submit`).

## Upload File
- **Source package:** `paper/arxiv/gateaudit_arxiv_submission.tar.gz`
- **Format:** Flat root-level `.tar.gz` containing `main.tex` (with pre-compiled BibTeX bibliography inlined), `generated_metrics.tex`, `generated_tables.tex`, `icml2026.sty`, `fancyhdr.sty`, and all 4 vector PDF figures (`fig1..fig4`). Zero `.aux`/`.log`/`.out`/`.pdf` clutter.

## Categories
- **Primary Category:** `cs.LG` (Machine Learning)
- **Secondary / Cross-list Categories:**
  - `stat.ML` (Machine Learning — Statistics)
  - `cs.AI` (Artificial Intelligence)
  - `cs.SE` (Software Engineering)

## Title
```text
GateAudit: Exact-Rational Risk-Limiting Audits with Causal Envelopes and Adaptive Re-Anchoring for Executable Agent Evaluation
```

## Authors
```text
Silu Panda
```
*(Affiliation: Independent Researcher)*

## Comments
```text
15 pages (8-page main text + Impact Statement, References, and Appendices A-D), 4 figures, 6 tables. Code, pip-installable package, and SHA-256 provenance artifacts: https://github.com/SiluPanda/gateaudit
```

## Abstract (1718 / 1,920 characters)
```text
Selecting the best agent among $M$ candidates across $N$ executable tasks (AppWorld, SWE-bench, EvalPlus) nominally requires $NM$ stateful rollouts. Fixed-budget evaluators (PULSE, UCB-E, Sequential Halving) lack anytime $\delta$-stopping guarantees, fixed-anchor risk-limiting audits (RLAs) lose efficiency when proxies invert rankings, and confidence-sequence bandits (WOR-CS LUCB) pay an $M$-way union bound while ignoring execution causality. We introduce GateAudit, a finite-sample, exact-rational framework certifying the exact tie-broken winner of a realized envelope-admissible matrix at risk $\delta \in (0,1)$ via: (i) CPPS-Mix, an exact-rational 4-point mixture supermartingale over Lazy-Row and Atomic-Cell units with zero $(M-1)$ union bound; (ii) engine-agnostic causal envelope tightening for prefix-invariant step-$K$ halting (CPPS-HC) and subset tests (CPPS-OC), paired with a frequentist hypergeometric Envelope Spot-Check; and (iii) GateAudit-Unified, combining multiplicity-free Phase A ($\delta_1 = 4\delta/5$) with conditional Phase B survivor re-anchoring ($\delta_2 = \delta/5$). Across 40 real SWE-bench Verified runs (counterfactual truncation), EvalPlus, and live AppWorld evaluations on three GPUs (Qwen3-8B plus two zero-signal Llama-3.1 tie-break runs), GateAudit cuts oracle/continuation cells 54%-87% at $K=40$/EvalPlus (6.6%-83.6% across $K \in \{10, 15, 20, 40\}$; 1.33x-3.60x fewer than Native PULSE CI-stop+Env at $M=12$, 0.99x-1.66x at $M=4$), caps worst-case empirical regret vs. min(CPPS-Mix, WOR-CS+Env) at 8.8%, and cuts live GPU wall-clock 19.8% vs. Stage-0 H100 E1 (~21%-24% order-adjusted on A100) while respecting $\delta=5\%$ on all well-specified deterministic envelopes.
```

## License Suggestion
- **arXiv.org perpetual, non-exclusive license** (standard default) or **CC BY 4.0**.

## Customizing Author Email Before Upload
To embed a personal email address in the correspondence footnote instead of the GitHub URL, run:
```bash
.venv/bin/python scripts/build_arxiv_bundle.py --email your.name@domain.com
```
