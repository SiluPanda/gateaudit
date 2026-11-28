# GateAudit: Area Chair Review #3 (final pre-submission audit)

**Bottom line:** The core theorem holds up. I re-derived Theorem 1 Steps 1–5, the Theorem 2 caps, the Theorem 2(a)/(b) interval alignment, Proposition 1 and Lemma 1 without finding a soundness bug. The problems are elsewhere:

- The abstract and introduction claim more than the paper's own tables support.
- A few numbers contradict each other.
- Some baselines are set up in ways a reviewer will call unfair.
- The checklist makes a statement that is false.

Nearly all of this can be fixed by editing text and tables.

> **Process blocker (please confirm first).** Today is 2026‑11‑27. The NeurIPS 2026 main and D&B deadlines (≈May 2026) have passed, and ICLR 2027's (≈late Sep 2026) almost certainly has too. The manuscript also cites arXiv 2609.32283 and 2611.10611, and its run ledgers are timestamped 2026‑11‑26 to 2026‑11‑28. That cannot be a NeurIPS 2026 submission. If this is a rehearsal, ignore this note. If not, retarget (ICML 2027 ≈ late Jan 2027 with an 8‑page main text, NeurIPS 2027, or TMLR) and swap the style file and checklist to match. All probabilities below assume a submission that is actually possible.

---

## 1. Mathematical rigor and notation

**Verified correct:**
- Eq. (3) threshold $h_a$, including the Step‑1 tie logic. Note that $h_a \ge 1$ always, because $\hat w$ wins proxy ties.
- Cap dominance for Eqs. (4), (5), (8) and (9).
- The conditional PPS law (14) and the bound $\E[F_s\mid\Fcal_{s-1}] \le 1$.
- Case B's single‑null use of Ville's inequality.
- The Theorem 2(a) identity $r>U^{\mathrm{HC}}_{\mathrm{rem}} \iff L_{\hat w}-U_a \ge \mathbb{1}[r_{\hat w}>r_a]$. I also checked the OC analogue by hand: it holds, but the paper never writes it out.
- Proposition 1 (the $2\delta$ coupling argument) and Lemma 1 (unbiasedness).

| # | Location | Issue | Severity |
|---|---|---|---|
| M1 | L129 | "if $\max W_u=0$, every $b$ is deterministically refuted at $t=0$" is **false** when $r(b)\le 0$: then $D\ge 0$, so $b$ is not refuted and must go to survivor completion. Also, "$t=0$" should be "at that wave start". | P1 |
| M2 | L129 vs L353 | The step probability is written with denominator $\sum_{v\in P}W_v$ (pool at wave start). Successive without‑replacement draws need $\sum_{v\in P^+_{s-1}}W_v$, which is what the appendix uses. | P1 |
| M3 | Alg. 1 L194/196 | The loop guard `P≠∅ ∧ R≠∅` gives an empty draw, and an infinite loop, when $P\neq\emptyset$ but every $W_u=0$. The guard should be $\{u\in P:W_u>0\}\neq\emptyset$. "Non‑dominant latched" (L202) is never defined. | P1 |
| M4 | Prop. 2(ii), L228 / L440 | $\operatorname{Var}(\xi_i)$ is undefined when matrices are fixed. The proof only treats $\varepsilon\equiv0$ and never shows that Atomic‑Cell "loses on both cells and tasks". Either give a concrete instance with computed $(c,d)$ or demote it to a Remark. Prop. 2(i) is an accounting identity on total work, not wall‑clock time (it ignores $W_{\mathrm{work}}$ parallelism). | P1 |
| M5 | L211 | "$w_i=10^{200}+1$ overflows to `inf`" is **wrong**: float64 holds $10^{200}$, and only the $+1$ is lost. What actually overflows is products such as $W_{\mathrm{act}}B\sim10^{400}$. Reword. | P1 |
| M6 | Symbol collisions | $K$ is both the step cap and the pivotal set (Prop. 1). $w$ means weights, winner, wave count (L221) and wave index (L351). $c$ is a candidate and a cell count. $m$ is a margin, a per‑rollout cost and $m_c$. $r$ is tie rank and residual. $U_c$ (score interval) clashes with $U_u(a)$ (cap). $M$ is both $\#$candidates and wealth. $B$ is both budget and credit. $W_{0,c}$ clashes with $W_u$. $R_0$ is a pool size and a scaffold. | P1 |
| M7 | Thm 1(i) L145 | $\tau_a$ is "inapplicable under the null", which makes it vacuous. It also omits the $(D=0\wedge B>0)$ refutation. Replace with "frozen at latch/refutation". | P2 |
| M8 | Thm 2(b) proof L422 | "By symmetric algebra" should be written out (a 3‑line check). | P2 |
| M9 | Lemma 1 | "Conditionally unbiased at every step" is wrong: the running mean is unbiased unconditionally, and each $Z_t$ is conditionally unbiased. The appendix title hard‑codes "Lemma 1". | P2 |
| M10 | Alg. 1 | It uses $(I_1..I_k)$ with `s=1…k`, while the text uses $(I_{t+1}..I_{t+k})$ with a global $s$. | P2 |

## 2. Numerical and cross‑reference consistency

**Verified consistent (recomputed):**
- All Table 2 percentages against their cell macros.
- The $53.3$–$85.4\%$ range, $20.11\%$, $22.2\%$, $19.8\%$, $4.5\%$, $18.8\%$, $17.6\%$, $52.2\%$, $62.5\%$ and $80.6\%$.
- 42–56% (actual 41.5–55.5), 0.8–5.7 pp, 3.6–13.6×, 1.6–2.0×, 7.8–8.2×, and 15–70% (Native PULSE).
- The K‑sweep ranges and every Table 5 regret against its own columns.
- Every error rate is a valid fraction of its stated $n$.

**Contradictions and unverifiable numbers:**

| # | Where | Problem |
|---|---|---|
| N1 | Abstract | "**2,400** Atom CPPS‑HC/OC runs": §5.2 gives 600 + 1,200 = **1,800**. You only reach 2,400 by silently adding three 200‑seed AppWorld traces. The ablation and K‑sweep runs (≈1,600 more) make "all" wrong in any case. State the composition. |
| N2 | Abstract | "**≤4.0%** across all certified arms": no table entry is above **1.5%**. ALPHA appears in the text and Fig. 4 but is **not tabulated anywhere**. |
| N3 | Abstract, L87 | "halves PP‑LUCB": true only on SWE‑bench (−47 to −52%). EvalPlus shows −27% (HE and MBPP at M=4), −34 to −40%, and up to −47%. |
| N4 | L69 | "causal halting cuts rollouts **>2×**": at M=12 it is 84.3/43.1 = **1.96×**. |
| N5 | Table 1, L264 | E2 total 1013.8 s ≠ 519.5 + 494.0 = **1013.5**. Blackwell 3038.4 ≠ 1492.5 + 1545.6 = **3038.1**. Rounding cannot explain either (the largest possible sums are 1013.6 and 3038.2). There is probably an unlisted ≈0.3 s routing step; state it. |
| N6 | L264 vs Table 1 | `\PathECrossRunMatch` = **36/36** in the text, but the table says **18/18** $C_0$ exact. |
| N7 | L499, L547 | "\$30.82 covered by \$30.00 + \$0.67": that sums to **\$30.67**, leaving \$0.15 unaccounted for. |
| N8 | L293 | "80× `plus_input`" applies to HumanEval+ only. MBPP+ has about **35×**. |
| N9 | Checklist L537 | It says MBPP+ uses "30%/70% folds", but Table 5 and §5.2 say 5 rotating folds. |
| N10 | L262, L68 | "84.62% pairwise error" = 11/13, which no metric over 6 scaffold pairs produces. Define it; the gate threshold in L234 depends on it. |
| N11 | Macros | `\PathECalHcNetWallS`=1571.3 > `\PathECalFullWallS`=1384.8: on the calibration split, HC + audit was **13.5% slower than full evaluation**. This is not reported. Report it or explain it, because it is a selective‑reporting risk. |
| N12 | Macros | Duplicate USD figures (38.4/18.1 against the K‑sweep's 39.2/17.3; 4.4 against 4.2). Delete or reconcile them before reviewers open the supplement. |
| N13 | L293 | With $b\le4.9\%$ and 14.6% audited cells, net time should be ≤18