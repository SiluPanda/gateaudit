| N13 | L293, `\HeMTwelveCostSavPct`, `\MbMTwelveCostSavPct` | The paper says `base_input` costs b ≤ 4.9% of the full suite, and HumanEval+ M=12 audits 14.6% of cells. If every cell cost the same, net time would be at most b/(1+b) + 0.146 ≈ 19.3% of full, a saving of at least 80.7%. The paper reports **71.9%**. MBPP+ predicts at least 75% and reports **71.8%**. Row Poll shows the same gap: 26.8% of cells should save about 73%, but the paper reports 66.3%. The likely cause is that purchased cells (where ŵ passes base, so the whole plus suite runs) cost more than average, while failing cells exit early. Say this and report the cost-weighted purchased fraction. Without it, "2.3–4.9%" looks inconsistent with the savings. |
| N14 | L264, `\BlackwellCrossArchMatch` | "Flips **5/18 trajectories**" cannot be right: there are 72 trajectories, and 18 is the task count. Say what "13/18" compares (the $R_0$ column? per‑task score vectors?). |
| N15 | Table 1, last row; `\PhaseOneBHcCells`, `\PhaseOneBHaltedCells` | `\PhaseOneBHcSavPct` = 79.4 = `\PhaseOneBHaltedFrac`, and 47.0 = 228 − 181 **exactly**. In the 57‑task trace audit, CPPS‑HC bought **every unhalted cell**, so the supermartingale saved nothing beyond deterministic envelope completion. Stage E2 is similar: 58 halted, 14 unhalted, 12 bought, so statistics saved 2 cells. The tables are internally consistent, but this changes what drives the headline (see F1). |
| N16 | Table 5 vs L293 | SWE‑bench fresh‑P1 at p/m = 2.0 has **+205.0 ± 136.9 s** regret. Its $t_4$ CI excludes 0, making it the only statistically significant regret in the table, and the text skips it. The negative regrets (−59.1, −51.0 s) only happen because `complete_full` is not among the fixed comparators (Atom/Row/Poll/Full). As defined, "regret vs. best fixed arm" is favourable to the selector by construction. |
| N17 | Table 3 vs Table 2 | One configuration (SWE, M=8, δ=0.05, $b$=16) appears with three numbers: 1653.6 (Table 2), 1670.8 (δ sweep) and 1664.7 (b sweep). Thm 1 shows 94.4% vs 94.0%, and Poll 71.8% vs 72.1%. Different seed blocks explain this; say so in the Table 3 caption. |
| N18 | L185 | "Shrinking $U^{\mathrm{HC}}_{\mathrm{rem}}$ by **3×–6×**" has no supporting table entry or macro. Add one or delete the claim. |
| N19 | Fig. 1a caption; Table 5 | "Normalized oracle wall‑clock cost … on SWE‑bench" comes from the additive model $T=dp+cm+wq$ with chosen p/m values. It is not measured, because the SWE‑bench trajectories are offline logs. Likewise, Table 5's SWE‑bench seconds come from "uniform nominal cell time" (L475). Label both **modeled**. |
| N20 | L316, L501, L557 | "53–85% of stateful agent rollouts": 85.4% is EvalPlus, which is stateless unit tests. AppWorld is 83.3% (live) and 79.4% (trace). The Conclusion's "cut executable evaluations by 53–85%" mixes up rollouts and cost. Measured live wall‑clock savings are **4.5–22.2%**, and calibration was **+13.5% slower** (N11). |
| N21 | L239, Table 2 caption | "Iterative SVD‑refitting baselines run 50/20 seeds" also covers UCB‑E, which does not refit an SVD. ALPHA's seed count and results are never given (N2). |

---

## 3. Experimental fairness, honesty and scope

| # | Issue | Why a reviewer will catch it | Fix | Sev. |
|---|---|---|---|---|
| **F1** | **The paper never separates the statistical engine from the envelope.** The natural baseline is deterministic envelope completion: evaluate every unsettled cell (`complete_full`, unknown‑only), with no statistics at all. It is missing from Tables 1 and 2. On AppWorld it **equals** CPPS‑HC (N15). On SWE‑bench M=12 it costs about 51% of NM (100 − 49.0% halted) against 43.1% for Atom‑HC, so the supermartingale adds roughly **8 pp**, not 57. | Anyone who subtracts `\PhaseOneBHaltedCells` from 228 sees it. It reframes the paper: the 53–85% comes mostly from the **causal envelope** (a simple deterministic observation), not from CPPS. | Add an "Envelope‑only (deterministic)" column to Tables 1 and 2 (CPU only, about 70 min). State plainly: "Most savings come from Theorem 2's envelope. Statistical certification adds X–Y pp on top, most on OC/EvalPlus." That is an honest and still strong story. | **P0** |
| **F2** | **"Ours" is not the best certified arm.** PP‑LUCB+Env is bold in **5/9** rows (SWE M=8, 12; HE M=4, 8, 12), and Atom/Row Thm 2 in only 4/9. PP‑LUCB+Env pays the $\alpha=\delta/M$ Bonferroni penalty and still beats Bonferroni‑free CPPS‑HC at SWE M=12 (37.4% vs 43.1%). So the Bonferroni‑free property is not what decides the result empirically. | This contradicts the abstract's framing, where avoiding the union bound is the headline (L57, L84, Fig. 1b). | Present the envelope as the engine‑agnostic contribution and claim PP‑LUCB+Env as yours (it is). Present CPPS as one valid engine that is best when ŵ = w\* and under OC. Drop "eliminates the (M−1) penalty" from Fig. 1b's message, or show a setting where it actually decides the outcome. | **P0** |
| **F3** | **PP‑LUCB+Env has no validity argument.** Pre‑seeding settled cells and dynamic leader switching inside PP‑LUCB is not covered by Theorem 2, which is specific to CPPS. | It is a new certified method with no proof. A stats reviewer will ask why its 0.0% error should be trusted. | Add a Corollary: pre‑seeded cells are $\Fcal_0$‑measurable, so the CS applies to residual populations of reduced size; leader switching is covered by the union over $M$ already in $\alpha=\delta/M$. Or label PP‑LUCB+Env "heuristic, empirically valid". | P1 |
| **F4** | **The fixed‑budget baselines are framed as if they break a guarantee.** "Exceed δ = 5% by 3.6–13.6×" (Fig. 4) and "22–60% wrong‑winner rates" (L57) suggest PULSE/UCB‑E violate something. PULSE only claims fixed‑budget CI validity, not δ‑correct point selection. Also: (i) the matched budget $B=\operatorname{round}(\E[c_{\mathrm{Thm2}}])$ uses oracle knowledge of your own adaptive cost; (ii) with $n=20$, 15% has a Clopper–Pearson CI of about [3%, 38%]; (iii) HE M=4 UCB‑E is **4.0%**, below δ, so "22–60%" is a SWE‑only range; (iv) PULSE‑ext is your own construction (Lemma 1), so it is a strawman risk. | A PULSE author is a likely reviewer. | Reword: "point selections at matched budget are wrong in X–Y% of runs; these methods do not offer δ‑stopping certificates". Add binomial CIs, and either a budget sweep ($0.5\times$, $1\times$, $2\times$ B) or PULSE stopped by its own CI separation. Drop "exceed δ by …". | **P0** |
| **F5** | **Live wall‑clock headlines use the most flattering comparator.** The Blackwell abstract number (−18.8%) is against E3 Row Poll, which is **slower than full evaluation** (+17.6% vs E0) and runs **without Turn‑1 forking**. Against full evaluation, Blackwell E2 saves only **4.5%**. On H100, the forked full baseline is E1, so the fair figure is **−19.8%**, not −22.2% vs unforked E0. Every live number is a single run (n=1) with no variance, and the one live calibration run where HC was *slower* (N11) is left out. | Reviewers read this as selective reporting. | Abstract: "−19.8% vs forked full evaluation (H100), −4.5% (Blackwell); single runs". Say E3 is unforked. Report the calibration slowdown with its cause (P1 + audit both cold?). Add ≥3 repeats of E0/E2, or call these "single‑run case studies". | **P0** |
| **F6** | **The SWE‑bench and EvalPlus envelopes are true by construction.** SWE‑bench HC comes from truncating logged trajectories at K=40, so prefix invariance holds trivially and "0 violations" is not evidence. The proprietary API agents used (Claude/GPT/Gemini, not temperature 0) would **not** reproduce prefixes if re‑run, so HC on SWE‑bench needs resuming from logged state at step K. EvalPlus OC holds by construction except for flaky tests and timeouts. The only real test of the envelope is AppWorld: 18 + 57 tasks, one model, n=1. | The abstract's "Across live H100/Blackwell AppWorld, SWE‑bench …" reads as if SWE‑bench was run live. | Call SWE‑bench a counterfactual trace‑replay study. Say the OC "0 violations" is a sanity check. State that HC for API agents needs deterministic replay or resume infrastructure (cite AgentReplay). | **P0** |
| **F7** | **API dollars: the headline does not survive.** At SWE‑bench M=12, the 56.9% rollout saving becomes **3.0–6.2%** dollar savings when P1 prefixes are not pre‑logged. Proxy‑free Row Poll saves 39.2%, and WOR‑CS LUCB 17.3%. The abstract mentions this only as "characterizing when upfront Step‑K API spend favors proxy‑free routing". | A key negative result is buried. | Put it in one abstract sentence and in the intro contributions. It is honest and actually supports the router contribution. | P1 |
| **F8** | **The prospective selector is evaluated optimistically.** The comparator set leaves out `complete_full` (N16). "Error rate 0.0%" is guaranteed, since every action is certified, so it is not a finding. The significant +205 s regret is not mentioned. p/m is synthetic, and SWE‑bench seconds are modeled. It is not explained how 5 folds become "50 total trials/regime". | Easy to criticise in rebuttal. | Add the `complete_full` fixed arm. Report every significant regret. Say that routing affects **only cost, never risk**, because all arms are certified (a real strength). Explain where the 50 trials come from. | P1 |
| **F9** | **Scope: the paper certifies the winner of one realized matrix.** Eq. (2) is over audit randomness for fixed $(\hat S,S^*)$. With stochastic agents, flaky SWE‑bench tests, or backend changes (5 flips H100→Blackwell, N14), $w^\star$ is itself random. GateAudit certifies "the winner of this run", not "the better agent". The 0.0% error rates (0/200 has a CP upper bound of 1.8%) measure conservativeness, not a merit beyond validity. | This is the first conceptual objection an ML reviewer will raise. | Add a paragraph on this in the Limitations section. Note that the guarantee holds for any $\hat S$, even one chosen after seeing $S^*$ (selecting K is risk‑free; only the cost estimates are optimistic). | P1 |
| **F10** | **Fail‑closed abort semantics are undefined.** After `CausalProxyViolationError`, what is output? If the fallback restarts two‑sided Thm 1 and reuses cells sampled under the HC design, validity needs an argument (adaptive design, partly spent wealth). | Theorem 2's guarantee is implicitly conditional on not aborting. | Specify the fallback, e.g. "abort → full census of unknown cells", which is trivially valid. Or prove that Thm 1 can restart with $\mathcal{O}$ pre‑seeded and fresh wealth. | P1 |
| **F11** | **Missing standard comparators.** LUCB is used but not cited (Kalyanakrishnan et al. 2012). There is no Sequential Halving or Track‑and‑Stop row. The missing deterministic envelope baseline (F1) matters most. | Common bandit‑reviewer request. | Add citations. One extra row is optional. | P2 |

---

## 4. Citations, related work, limitations and checklist

### 4a. Novelty attribution (most important)

- **C1 (P0): The Bonferroni‑free property is standard in SHANGRLA, not new.** In SHANGRLA, a wrong outcome implies at least one assertion's null is true. Certification needs *all* assertions rejected, so P(certify wrong) ≤ P(reject that one true null) ≤ α, with no multiplicity correction. Case B of your Step 5 is exactly this argument. The paper presents "without an $(M-1)$ Bonferroni penalty" as a headline contribution (Abstract, L84, Fig. 1b) and contrasts it only with LUCB. **Fix:** "Like SHANGRLA's assertion framework, GateAudit inherits multiplicity‑free certification. Our contributions are (i) active‑conditioned PPS‑WOR with deterministic precedence and survivor completion for tie‑broken winners, (ii) causal envelopes, (iii) serving‑unit routing."
- **C2 (P1): Sampling proportional to error bound is classic.** $W_u=\max_b U_u(b)$ is PPEB (Aslam, Popa & Rivest 2008, EVT). Cite it, plus Stark's 2010 "Super‑simple simultaneous single‑ballot RLAs" for overstatement caps. **Betting‑martingale RLAs** — RiLACS (Waudby‑Smith, Stark & Ramdas 2021) and stratified betting (Spertus & Stark, "Sweeter than SUITE", 2022) — are the closest prior work to CPPS‑WOR and are not cited.
- **C3 (P1): Best‑arm identification is uncited.** LUCB (Kalyanakrishnan et al., ICML 2012), Sequential Halving (Karnin, Koren & Somekh 2013), Track‑and‑Stop (Garivier & Kaufmann 2016).
- **C4 (P1): LLM‑evaluation neighbours are missing.** Prediction‑powered ranking of LLMs (Chatzi et al., NeurIPS 2024), efficient benchmarking (Perlitz et al., NAACL 2024), and batch‑invariant/deterministic inference (Thinking Machines' "Defeating Nondeterminism in LLM Inference", 2025, the obvious precursor to Detent).
- **C5 (P1): The PP‑LUCB attribution is fragile.** Ao et al. (2026) is a service‑systems paper. Reviewers will ask whether "PP‑LUCB" is a method in that paper or your adaptation. Say "our LUCB instantiation of Ao et al.'s prediction‑powered estimator" and describe the implementation in the appendix.
- **C6 (P2): Very recent and concurrent citations.** Detent (2611.10611) and AgentReplay (2609.32283) were posted weeks ago. Your H100 determinism relies on Detent's kernels; mark it as concurrent work and state which artifacts you used. PULSE (2605.10405) is fine as prior work for a 2027 venue.
- **C7 (P2): Bib hygiene.**
  - `stark2020shangrla`: booktitle should be the FC 2020 Workshops (Voting'20), LNCS 12063.
  - `stark2023alpha`: verify the page range.
  - `yang2025qwen3`: an `@misc` with `{Qwen Team}` is fine.
  - Add `ville1939` (optional).

### 4b. Related work section (P1)

Two paragraphs (L307–309) are thin for a paper at the meeting point of RLAs, best‑arm identification, PPI and serving. If you retarget to ICML (8 pages), move a fuller related‑work section to the appendix and keep a 4‑sentence positioning paragraph in the main text: what is inherited (SHANGRLA, PPEB, betting CS) and what is new.

### 4c. Limitations: missing items (P1)

The current Limitations (L314) cover only envelope preconditions, backend drift, API spend and the dev‑split policy. Add:

1. Certification applies to a realized matrix, not to population or expected performance (F9).
2. The SWE‑bench and EvalPlus envelopes hold by construction; real envelope evidence is AppWorld only, with one model and 18 + 57 tasks (F6).
3. Live wall‑clock figures are single runs; savings range from −4.5% to −22.2%, and one calibration run was +13.5% (F5, N11).
4. Most savings come from the deterministic envelope (F1).
5. Gate thresholds (85%, 50%) are ad hoc, and the "pairwise disagreement error" metric is undefined (N10).
6. Abort/fallback semantics (F10).

### 4d. NeurIPS checklist audit

| Item | Current | Problem | Correct action | Sev. |
|---|---|---|---|---|
| **1 Claims** (L512) | Yes + "*every empirical metric in the abstract … is auto‑generated directly from SHA‑256‑verified JSON artifacts*" | **False.** The abstract and intro hard‑code 2,400; ≤0.5%; ≤4.0%; 22–60%; 15–70%; 84.62%; >2×; "halves". The body hard‑codes 3×–6×, 1.6–2.0×, 42–56%, 0.8–5.7 pp, 80×, 2.3–4.9%, \$30.82 and 53–85%. **≤4.0% matches no artifact at all** (N2). The generated macros contain unreconciled duplicates (N12). This is the false checklist statement flagged in the bottom line. | Either macro‑ize every number (and add a CI check that greps for bare numerals in the abstract and intro), or reword to "core metrics in Tables 1–5 are auto‑generated". Fix N1–N4 regardless. A "Yes" on Claims is defensible only after F1, F2, F5 and F6. | **P0** |
| 3 Theory | Yes, "complete (and correct) proof" | Prop. 2(ii) is not proved (M4). Thm 2(b) says "symmetric algebra" (M8). Lemma 1 is misstated (M9). PP‑LUCB+Env has no proof (F3). Abort semantics are undefined (F10). | Fix, or demote Prop. 2(ii) to a Remark and add the PP‑LUCB+Env corollary. | P1 |
| 6 Settings (L537) | "30%/70% folds on MBPP+" | **False**: §5.2 and Table 5 use 5 rotating folds (N9). | Correct the text. | **P0** |
| 7 Significance | Yes | No CIs on wrong‑winner rates or on Table 2 cell means. The 200 seeds capture only audit randomness over one fixed matrix. Live runs are n=1. | Add Clopper–Pearson CIs and ±SE. Say what the seeds randomize. Disclose n=1. | P1 |
| 8 Compute | Yes | The \$30.82 vs \$30.67 mismatch (N7) is repeated here. | Reconcile. | P1 |
| 10 Broader impacts | Yes ("both positive and negative") | Only positive impacts are discussed. Negatives are missing: false confidence when the envelope is misapplied in safety evaluations; cheaper certification encouraging leaderboard overfitting or benchmark hill‑climbing; a "certified winner" being misread as population superiority. | Add 2–3 sentences on negative impacts. | P1 |
| 12 Licenses | Yes | Missing: HumanEval (MIT) and MBPP (CC‑BY‑4.0) underlying data; the `SWE-bench/experiments` trajectories and the terms of use of proprietary‑model outputs (Claude/GPT/Gemini/Kimi/etc.); mini‑swe‑agent (MIT); EvalPlus release generations. | Complete the list. | P1 |
| 16 LLM usage | Yes ("LLMs are evaluated subjects") | It misreads the question, which asks about LLMs as a method component. | Answer "NA (LLMs are evaluation subjects, not methodology components)", and declare any LLM‑assisted writing or coding if the venue requires it. | P2 |
| All | NeurIPS 2026 checklist | Wrong venue/year (process blocker). ICML 2027 uses an Impact Statement and no checklist; NeurIPS 2027 will issue a new checklist version. | Swap when retargeting. | **P0** |
| 5 Open access | Yes | Hashes are truncated (`dd9cb78c...`, `af84d4ef...`). | Give full hashes in the supplement README. | P2 |

---

## 5. Final calibrated assessment

### Verdict: **BORDERLINE as submitted → PASS WITH MINOR FIXES once the P0s are closed**

The theory is sound: Theorem 1, Theorem 2(a)/(b), Prop. 1 and Lemma 1 all re‑derive. The engineering is careful: exact rationals, fail‑closed checks, ledgers. The causal‑envelope idea is a real, reusable insight. But the paper credits its savings to the wrong mechanism (F1, F2). It presents an inherited property as novel (C1). It uses flattering comparators for the live headlines (F5) and frames baselines as violating guarantees they never claim (F4). Some printed numbers contradict each other (N1–N7, N9), and one checklist justification is false. None of this needs new theory. The only new compute is the envelope‑only column (CPU, about 70 min) and, optionally, a few live repeats.

### Score

| | NeurIPS (1–10) | Confidence (1–5) |
|---|---|---|
| **As submitted** | **5**: marginally below acceptance. Sound and useful, but the overclaiming will dominate reviews. | **4** |
| **After all P0s plus most P1s** | **6**: marginal accept. Honest framing: "the envelope gives most of the savings; certification adds a guarantee and X pp". | 4 |

### Calibrated acceptance probabilities

*These assume the process blocker is resolved by retargeting. NeurIPS 2026 and ICLR 2027 deadlines have passed, so for those venues the number refers to the next cycle.*

| Venue | As‑is | After P0+P1 | Rationale |
|---|---|---|---|
| **NeurIPS 2027 Main** (≈May 2027) | 20–28% | **32–42%** | Sound theory plus live systems is a rare combination. The main risks are a stats reviewer citing SHANGRLA/PPEB, a bandit reviewer seeing PP‑LUCB+Env win, and a "fixed‑matrix scope" objection. Honest framing turns these into acknowledged trade‑offs. |
| **NeurIPS 2027 D&B** | 8–15% | 18–28% | Not a dataset or benchmark. It fits only if reframed as "certified, cost‑aware benchmarking methodology" with released evaluation matrices and ledgers as the asset. Reviewers there value release quality, which is a strength here. |
| **ICLR 2027** | — (deadline passed) | (ICLR 2028: 30–40%) | Same profile as NeurIPS. Open review punishes visible number contradictions harder. |
| **ICML 2027** (≈late Jan 2027) | 20–28% | **30–40%** | Needs a cut from 9 to 8 pages: move Prop. 2, Table 1 detail and related work to the appendix. ICML's theory‑leaning reviewers will appreciate Theorem 2's cap algebra but will press hardest on C1. |
| **MLSys 2027/2028** | 12–20% | 20–30% | The MLSys 2027 deadline has very likely passed, so plan for 2028. The systems evidence is thin: one GPU, one model, 18 tasks, n=1 runs, and −4.5% on Blackwell. It needs repeated runs, multi‑GPU scale and a stronger forking/continuation evaluation. |
| **OSDI / SOSP** | <5% | 5–8% | No systems mechanism deep enough for these venues. The serving pieces (RadixCache forking, replay) are integrations. |
| **TMLR** (rolling; recommended fallback) | 45–55% | **65–78%** | TMLR checks claims against evidence, not novelty thresholds. Once the overclaims are fixed, it is a strong fit with no deadline risk. |

### Consolidated fix list

#### P0: must fix before submission

1. **Retarget the venue.** Pick ICML 2027, NeurIPS 2027 or TMLR. Swap the style file and checklist (or impact statement), and for ICML cut to 8 pages.
2. **Fix the false checklist statements.** Item 1 (L512): drop the "every empirical metric … auto‑generated" justification, or make it true by macro‑izing every number in the abstract and intro. Item 6 (L537): fix "30%/70% folds".
3. **Correct the abstract and intro numbers.**
   - N1: replace "2,400" with "1,800 benchmark + 600 AppWorld‑trace", or state the composition.
   - N2: delete "≤4.0%", or tabulate ALPHA and use the true maximum (1.5%).
   - N3: change "halves PP‑LUCB" to "cuts PP‑LUCB rollouts 27–52%".
   - N4: change ">2×" (L69) to "≈2×" or "1.96×".
4. **Fix the printed contradictions.**
   - N5: Table 1 totals (1013.8 vs 1013.5; 3038.4 vs 3038.1). State the routing overhead.
   - N6: L264 `\PathECrossRunMatch` 36/36 vs Table 1's 18/18.
   - N7: L499/L547 \$30.82 vs \$30.67.
5. **Add the envelope‑only deterministic baseline** (`complete_full`, unknown‑only) to Tables 1 and 2. Disclose that the AppWorld trace audit bought exactly all unhalted cells (`\PhaseOneBHcCells` = 228 − `\PhaseOneBHaltedCells`) and that E2 bought 12 of 14. Reattribute the savings in the abstract and contributions (F1).
6. **Present the envelope as the engine‑agnostic contribution**, and acknowledge that PP‑LUCB+Env is best in 5/9 rows of Table 2. Remove "Bonferroni‑free" as the decisive empirical advantage, including from the Fig. 1b message (F2).
7. **Credit SHANGRLA for multiplicity‑free certification** (C1). Restate the novelty as active‑conditioned PPS‑WOR, deterministic precedence and survivor completion, causal envelopes, and unit routing.
8. **Reframe the fixed‑budget baselines.** Remove "exceed δ by 3.6–13.6×" (Fig. 4) and "22–60%" (L57). Add binomial CIs and say these methods do not offer δ‑stopping (F4).
9. **Fix the live headlines.** Use −19.8% vs forked E1 (H100) and −4.5% vs E0 (Blackwell). Disclose that E3 is unforked and slower than full evaluation, that all runs are single runs, and the +13.5% calibration slowdown (`\PathECalHcNetWallS` > `\PathECalFullWallS`) (F5, N11).
10. **Label simulated evidence.** SWE‑bench HC is a counterfactual trace‑replay study (envelope true by construction). The EvalPlus OC "0 violations" is a sanity check. Fig. 1a and the Table 5 SWE‑bench seconds are modeled (F6, N19).

#### P1: should fix (high value, low effort)

- **Math:** M1 (L129 refutation claim when $r\le0$), M2 (step‑probability denominator), M3 (Alg. 1 loop guard; define "non‑dominant latched"), M4 (demote Prop. 2(ii) to a Remark or give an instance; (i) is about work, not wall‑clock time), M5 (float64 overflow example), M6 (symbol collisions).
- **Theory gaps:**
  - F3: add a validity corollary for PP‑LUCB+Env.
  - F10: specify the abort/fallback semantics.
- **Numbers:**
  - N8: L293 "80× `plus_input`" is HumanEval+ only.
  - N10: define "84.62% pairwise error".
  - N12: reconcile the duplicate USD macros (`\SweMTwelveRowPollUsdSavPct` vs `\SweKSweepRowPollUsdSavPct`; `\SweMTwelveCostSavPct` vs K=40).
  - N13: explain cost‑weighted purchasing.
  - N14: define "5/18 trajectories".
  - N17: seed‑block note in the Table 3 caption.
  - N18: support or remove "3×–6×".
  - N20: fix the "53–85% of stateful rollouts" wording (L316/L501/L557).
  - N21: seed counts for UCB‑E and ALPHA.
- **Dollars and selector:**
  - F7: put SWE‑bench dollar savings (3.0–6.2% vs 39.2% for Row Poll) in the abstract.
  - F8 / N16: add a `complete_full` fixed arm to Table 5, report the +205 s regret, explain "50 trials/regime", and say routing affects cost, not risk.
- **Scope:** F9: add the "realized‑matrix winner" limitation and the robustness of the guarantee to proxy selection.
- **Citations:** C2–C5 (PPEB, Super‑simple, RiLACS, Sweeter than SUITE, LUCB, Sequential Halving, Track‑and‑Stop, prediction‑powered ranking, efficient benchmarking, deterministic inference). Clarify the PP‑LUCB provenance.
- **Checklist:**
  - Items 3, 7, 8: theory, statistical significance and compute fixes from 4d.
  - Item 10: add negative broader impacts.
  - Item 12: add HumanEval/MBPP data licenses, `SWE-bench/experiments` and mini‑swe‑agent licenses, and proprietary‑model output terms.
- **Limitations:** expand per §4c.

#### P2: optional / camera‑ready

- M7 (wording of $\tau_a$), M8 (write out the Thm 2(b) algebra), M9 (Lemma 1 unbiasedness statement and title), M10 (Alg. 1 index notation).
- F11: optional Sequential Halving / Track‑and‑Stop row.
- C6: mark Detent and AgentReplay as concurrent work. C7: bib hygiene (SHANGRLA booktitle, ALPHA pages).
- Shorten the abstract (about 330 words of dense macros) to about 200 words with three headline numbers.
- Checklist item 16 (LLM declaration) answered as NA; full hashes in the supplement.
- Move Related Work to the appendix for the ICML page budget.

**Bottom line for the authors:** the theorem is correct and the envelope idea is good. Ten text and table edits (plus one CPU‑only column) separate a likely reject for overclaiming from a solid borderline‑accept. Do the P0s first, then decide on the venue. If the deadline is very close, TMLR is the safest place for this paper.
