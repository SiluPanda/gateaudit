#!/usr/bin/env python3
"""
Build a self-contained, arXiv-ready LaTeX preprint and upload tarball from `paper/main.tex`.

Leaves the blind ICML submission (`paper/main.tex`, `paper/main.pdf`) untouched.
Outputs inside `paper/arxiv/`:
  - `main.tex` (non-blind `[preprint]` ICML style, flat root paths, clean arXiv PDF metadata)
  - `main.bbl` (pre-compiled BibTeX bibliography required by arXiv)
  - `main.pdf` (local preview PDF compiled from the exact unpacked tarball)
  - `gateaudit_arxiv_submission.tar.gz` (flat root-level tarball ready for direct arXiv upload)
  - `ARXIV_METADATA.md` (copy-paste Title, Abstract <= 1920 chars, Categories, Comments)
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
ARXIV_DIR = PAPER_DIR / "arxiv"

FLAT_FIGURES = [
    "fig1_architecture.pdf",
    "fig2_m40_and_phase.pdf",
    "fig3_live_gpu.pdf",
    "fig4_frontier_and_spotcheck.pdf",
]

DEFAULT_REPO_URL = "https://github.com/SiluPanda/gateaudit"


def transform_main_tex(
    src: str,
    *,
    author: str,
    affiliation: str,
    contact_tex: str,
    repo_url: str,
) -> str:
    """Convert blind ICML `paper/main.tex` into a non-blind, flat-path arXiv preprint."""
    out = src

    # 1. Replace top banner with arXiv \pdfoutput=1 header (standalone on line 2 for arXiv pdflatex, skipped under XeTeX/Tectonic)
    old_banner = (
        "%%%%%%%% ICML 2027 SUBMISSION --- GATEAUDIT %%%%%%%%%%%%%%%%%\n"
        "% Uses latest official ICML LaTeX kit (icml2026.sty); swap to icml2027.sty upon release.\n"
    )
    new_banner = (
        "\\ifdefined\\XeTeXversion\\else\n"
        "\\pdfoutput=1\n"
        "\\fi\n"
        "%%%%%%%% ARXIV PREPRINT --- GATEAUDIT %%%%%%%%%%%%%%%%%\n"
    )
    assert old_banner in out, "Expected ICML top banner not found in paper/main.tex"
    out = out.replace(old_banner, new_banner, 1)

    # 2. Switch to preprint mode and override hardcoded ICML 2026 PDF metadata
    old_style = (
        "% Blind review submission style (ICML two-column format)\n"
        "\\usepackage{icml2026}\n"
    )
    new_style = (
        "% Preprint style (no line numbers, real authors, clean Preprint footer)\n"
        "\\usepackage[preprint]{icml2026}\n"
        "\\hypersetup{%\n"
        "  pdftitle={GateAudit: Exact-Rational Risk-Limiting Audits with Causal Envelopes and Adaptive Re-Anchoring for Executable Agent Evaluation},%\n"
        f"  pdfauthor={{{author}}},%\n"
        "  pdfsubject={arXiv Preprint},%\n"
        "  pdfkeywords={Risk-Limiting Audits, Anytime-Valid Inference, LLM Agents, Best-Arm Identification, Executable Evaluation},%\n"
        "}\n"
    )
    assert old_style in out, "Expected blind icml2026 usepackage block not found in paper/main.tex"
    out = out.replace(old_style, new_style, 1)

    # 3. Replace anonymous author block with real author/affiliation/contact
    old_authors = (
        "  \\begin{icmlauthorlist}\n"
        "    \\icmlauthor{Anonymous Authors}{anon}\n"
        "  \\end{icmlauthorlist}\n"
        "\n"
        "  \\icmlaffiliation{anon}{Anonymous Institution}\n"
        "  \\icmlcorrespondingauthor{Anonymous}{anonymous@example.org}\n"
    )
    new_authors = (
        "  \\begin{icmlauthorlist}\n"
        f"    \\icmlauthor{{{author}}}{{ind}}\n"
        "  \\end{icmlauthorlist}\n"
        "\n"
        f"  \\icmlaffiliation{{ind}}{{{affiliation}}}\n"
        f"  \\icmlcorrespondingauthor{{{author}}}{{{contact_tex}}}\n"
    )
    assert old_authors in out, "Expected anonymous author block not found in paper/main.tex"
    out = out.replace(old_authors, new_authors, 1)

    # 4. Flatten figure paths (`figures/fig*.pdf` -> `fig*.pdf`)
    for fig in FLAT_FIGURES:
        old_fig = f"figures/{fig}"
        assert old_fig in out, f"Expected figure reference {old_fig} not found"
        out = out.replace(old_fig, fig)

    # 5. Add public repository link in Contributions and Appendix D
    old_contrib = (
        "\\paragraph{Contributions.} \\textbf{GateAudit} (Figure~\\ref{fig:arch}) "
        "addresses all four bottlenecks in a pip-installable, exact-rational package:"
    )
    new_contrib = (
        "\\paragraph{Contributions.} \\textbf{GateAudit} (Figure~\\ref{fig:arch}; "
        f"code at \\url{{{repo_url}}}) "
        "addresses all four bottlenecks in a pip-installable, exact-rational package:"
    )
    assert old_contrib in out, "Expected Contributions lead-in not found"
    out = out.replace(old_contrib, new_contrib, 1)

    old_supp = "in the supplement \\texttt{README.md}."
    new_supp = f"in the public repository (\\url{{{repo_url}}})."
    assert old_supp in out, "Expected supplement README.md reference not found"
    out = out.replace(old_supp, new_supp, 1)

    # 6. Sanity check: zero anonymous placeholders remaining
    for forbidden in ("Anonymous Authors", "Anonymous Institution", "anonymous@example.org"):
        assert forbidden not in out, f"Found leftover blind placeholder: {forbidden}"

    return out


def build_arxiv_metadata(author: str, affiliation: str, repo_url: str, page_count: int) -> str:
    """Create copy-paste arXiv web-form metadata (verifying Abstract <= 1920 chars)."""
    title = (
        "GateAudit: Exact-Rational Risk-Limiting Audits with Causal Envelopes "
        "and Adaptive Re-Anchoring for Executable Agent Evaluation"
    )
    abstract = (
        "Selecting the best agent among $M$ candidates across $N$ executable tasks "
        "(AppWorld, SWE-bench, EvalPlus) nominally requires $NM$ stateful rollouts. "
        "Fixed-budget evaluators (PULSE, UCB-E, Sequential Halving) lack anytime "
        "$\\delta$-stopping guarantees, fixed-anchor risk-limiting audits (RLAs) lose "
        "efficiency when proxies invert rankings, and confidence-sequence bandits "
        "(WOR-CS LUCB) pay an $M$-way union bound while ignoring execution causality. "
        "We introduce GateAudit, a finite-sample, exact-rational framework certifying "
        "the exact tie-broken winner of a realized envelope-admissible matrix at risk "
        "$\\delta \\in (0,1)$ via: (i) CPPS-Mix, an exact-rational 4-point mixture "
        "supermartingale over Lazy-Row and Atomic-Cell units with zero $(M-1)$ union "
        "bound; (ii) engine-agnostic causal envelope tightening for prefix-invariant "
        "step-$K$ halting (CPPS-HC) and subset tests (CPPS-OC), paired with a "
        "frequentist hypergeometric Envelope Spot-Check; and (iii) GateAudit-Unified, "
        "combining multiplicity-free Phase A ($\\delta_1 = 4\\delta/5$) with "
        "conditional Phase B survivor re-anchoring ($\\delta_2 = \\delta/5$). Across "
        "40 real SWE-bench Verified runs (counterfactual truncation), EvalPlus, and "
        "live AppWorld evaluations on three GPUs (Qwen3-8B plus two zero-signal "
        "Llama-3.1 tie-break runs), GateAudit cuts oracle/continuation cells 54%-87% "
        "at $K=40$/EvalPlus (6.6%-83.6% across $K \\in \\{10, 15, 20, 40\\}$; 1.33x-3.60x "
        "fewer than Native PULSE CI-stop+Env at $M=12$, 0.99x-1.66x at $M=4$), caps "
        "worst-case empirical regret vs. min(CPPS-Mix, WOR-CS+Env) at 8.8%, and cuts "
        "live GPU wall-clock 19.8% vs. Stage-0 H100 E1 (~21%-24% order-adjusted on "
        "A100) while respecting $\\delta=5\\%$ on all well-specified deterministic envelopes."
    )
    assert len(abstract) <= 1920, f"arXiv abstract exceeds 1920 chars: {len(abstract)}"

    return f"""# arXiv Submission Metadata — GateAudit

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
{title}
```

## Authors
```text
{author}
```
*(Affiliation: {affiliation})*

## Comments
```text
{page_count} pages (8-page main text + Impact Statement, References, and Appendices A-D), 4 figures, 6 tables. Code, pip-installable package, and SHA-256 provenance artifacts: {repo_url}
```

## Abstract ({len(abstract)} / 1,920 characters)
```text
{abstract}
```

## License Suggestion
- **arXiv.org perpetual, non-exclusive license** (standard default) or **CC BY 4.0**.

## Customizing Author Email Before Upload
To embed a personal email address in the correspondence footnote instead of the GitHub URL, run:
```bash
.venv/bin/python scripts/build_arxiv_bundle.py --email your.name@domain.com
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build arXiv preprint and upload tarball.")
    parser.add_argument("--author", default="Silu Panda")
    parser.add_argument("--affiliation", default="Independent Researcher")
    parser.add_argument("--email", default="", help="Optional correspondence email (defaults to GitHub repo URL)")
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    args = parser.parse_args()

    contact_tex = f"\\mbox{{{args.email.strip()}}}" if args.email.strip() else f"\\url{{{args.repo_url}}}"

    ARXIV_DIR.mkdir(parents=True, exist_ok=True)
    # Clean previous build artifacts in paper/arxiv
    for child in ARXIV_DIR.iterdir():
        if child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)

    # 1. Transform main.tex and copy flat dependencies
    src_tex = (PAPER_DIR / "main.tex").read_text()
    arxiv_tex = transform_main_tex(
        src_tex,
        author=args.author,
        affiliation=args.affiliation,
        contact_tex=contact_tex,
        repo_url=args.repo_url,
    )
    (ARXIV_DIR / "main.tex").write_text(arxiv_tex)

    for fname in ("generated_metrics.tex", "generated_tables.tex", "icml2026.sty", "fancyhdr.sty"):
        shutil.copy2(PAPER_DIR / fname, ARXIV_DIR / fname)
    for fig in FLAT_FIGURES:
        shutil.copy2(PAPER_DIR / "figures" / fig, ARXIV_DIR / fig)

    # Temporarily copy .bib & .bst solely to generate `main.bbl` via BibTeX
    shutil.copy2(PAPER_DIR / "references.bib", ARXIV_DIR / "references.bib")
    shutil.copy2(PAPER_DIR / "icml2026.bst", ARXIV_DIR / "icml2026.bst")

    # 2. First pass with tectonic to generate `main.bbl`
    subprocess.run(
        ["tectonic", "-X", "compile", "main.tex", "--keep-logs", "--keep-intermediates"],
        cwd=ARXIV_DIR,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert (ARXIV_DIR / "main.bbl").is_file(), "Failed to generate main.bbl!"
    bbl_txt = (ARXIV_DIR / "main.bbl").read_text()
    assert len(bbl_txt) > 1000 and "\\begin{thebibliography}" in bbl_txt, "Generated main.bbl looks invalid!"

    # Check warnings from first compile
    log_txt = (ARXIV_DIR / "main.log").read_text(errors="replace")
    bad_lines = [
        ln for ln in log_txt.splitlines()
        if any(k in ln for k in ("Overfull", "Missing character", "Font Warning", "Title Suppressed", "undefined"))
    ]
    if bad_lines:
        print("WARNING lines in initial build:\n" + "\n".join(bad_lines[:15]))

    # Inline the BibTeX-generated .bbl directly into main.tex (arXiv-recommended: immune to BibTeX/engine quirks)
    old_bib = "\\bibliography{references}\n\\bibliographystyle{icml2026}"
    assert old_bib in arxiv_tex, "Expected \\bibliography{references} block not found in main.tex"
    inlined_bib = (
        "% Pre-compiled BibTeX bibliography (generated from references.bib via icml2026.bst for arXiv)\n"
        + bbl_txt.strip()
    )
    arxiv_tex_final = arxiv_tex.replace(old_bib, inlined_bib, 1)
    (ARXIV_DIR / "main.tex").write_text(arxiv_tex_final)

    # Remove .bib, .bst, standalone .bbl, and build intermediates from paper/arxiv
    for tmp_f in ("references.bib", "icml2026.bst", "main.bbl", "main.aux", "main.blg", "main.log", "main.out", "main.pdf"):
        p = ARXIV_DIR / tmp_f
        if p.exists():
            p.unlink()

    # 3. Package flat arXiv submission tarball (zero AppleDouble files, zero nested dirs)
    bundle_files = [
        "main.tex",
        "generated_metrics.tex",
        "generated_tables.tex",
        "icml2026.sty",
        "fancyhdr.sty",
        *FLAT_FIGURES,
    ]
    tar_path = ARXIV_DIR / "gateaudit_arxiv_submission.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fname in bundle_files:
            tf.add(ARXIV_DIR / fname, arcname=fname)

    # 4. Self-verify tarball in an isolated temp dir (WITHOUT .bib or .bst — exact arXiv environment!)
    with tempfile.TemporaryDirectory(prefix="gateaudit_arxiv_test_") as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp_path, filter="data")
        extracted = sorted(p.name for p in tmp_path.iterdir())
        assert extracted == sorted(bundle_files), f"Unexpected tarball contents: {extracted}"

        # Compile standalone with NO references.bib / NO icml2026.bst!
        res = subprocess.run(
            ["tectonic", "-X", "compile", "main.tex", "--keep-logs", "--keep-intermediates"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Standalone arXiv tarball compile FAILED:\n{res.stdout}\n{res.stderr}")

        log2 = (tmp_path / "main.log").read_text(errors="replace")
        bad2 = [
            ln for ln in log2.splitlines()
            if any(k in ln for k in ("Overfull", "Missing character", "Font Warning", "Title Suppressed", "Warning:.*undefined", "Citation .* undefined", "Reference .* undefined"))
        ]
        if bad2:
            print("STANDALONE TARBALL WARNINGS:\n" + "\n".join(bad2[:15]))
        else:
            print("[OK] Standalone no-BibTeX tarball compile succeeded with ZERO warnings!")

        aux2 = (tmp_path / "main.aux").read_text(errors="replace")
        m_eom = re.search(r"\\newlabel\{end_of_main\}\{\{[^}]*\}\{([^}]*)\}", aux2)
        eom_page = m_eom.group(1) if m_eom else "?"
        print(f"[OK] Standalone main body ends on page: {eom_page}")

        # Copy verified standalone-compiled PDF to paper/arxiv/main.pdf for user preview
        shutil.copy2(tmp_path / "main.pdf", ARXIV_DIR / "main.pdf")

    # 5. Inspect PDF metadata & page count
    info = subprocess.run(["pdfinfo", str(ARXIV_DIR / "main.pdf")], capture_output=True, text=True, check=True).stdout
    m_pg = re.search(r"Pages:\s+(\d+)", info)
    page_count = int(m_pg.group(1)) if m_pg else 15
    print(f"[OK] Verified PDF metadata:\n{info.strip()}")

    # Verify zero undefined citations ("?") or anonymous strings in extracted PDF text
    pdf_txt = subprocess.run(["pdftotext", str(ARXIV_DIR / "main.pdf"), "-"], capture_output=True, text=True, check=True).stdout
    for forbidden in ("Anonymous Authors", "Anonymous Institution", "Under review by the", "??", "AUTHORERR"):
        assert forbidden not in pdf_txt, f"Forbidden string found in arXiv PDF: {forbidden!r}"
    print("[OK] Zero anonymous strings, zero Under-Review notices, zero '??', zero AUTHORERR in arXiv PDF!")

    # 6. Write ARXIV_METADATA.md
    meta_md = build_arxiv_metadata(args.author, args.affiliation, args.repo_url, page_count)
    (ARXIV_DIR / "ARXIV_METADATA.md").write_text(meta_md)

    print(f"[OK] arXiv bundle ready: {tar_path} ({tar_path.stat().st_size:,} bytes, {len(bundle_files)} root files)")
    print(f"[OK] Preview PDF ready:  {ARXIV_DIR / 'main.pdf'} ({(ARXIV_DIR / 'main.pdf').stat().st_size:,} bytes, {page_count} pages)")


if __name__ == "__main__":
    main()
