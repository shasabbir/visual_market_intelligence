# VMI • IEEE Access working paper, 1 January 2027

The active entry point is `main.tex`. The paper now covers all stages through the 2025 evaluation, discussion and conclusion. The author block and disclosures require author review. Review `vmi_draft.pdf`. The original class, style, fonts and logo came from the project's IEEE Access template (see `template-provenance.json`). Author information and the manuscript DOI are intentionally unassigned.

Build from this directory in PowerShell with MiKTeX or TeX Live. The four vector PDFs are included. Regeneration is needed only if the TikZ sources change. The commands below build the figures first, keeping PGF's calendar and color handling separate from the official class.

```powershell
New-Item -ItemType Directory -Force build
Push-Location figures
foreach ($name in @('timing','model','bound','paired')) {
    pdflatex -interaction=nonstopmode -halt-on-error "-output-directory=../build" "$name-export.tex"
    if ($LASTEXITCODE -ne 0) { throw "Figure build failed for $name" }
    Copy-Item "../build/$name-export.pdf" "$name.pdf"
}
Pop-Location
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
bibtex build/main
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
```

Review `build/main.log` and `build/main.pdf` before refreshing the review copy. Use `pdftotext -raw` for DOI checks because column-preserving extraction can interleave broken lines. The class emits output box diagnostics for its header/footer and title decorations. Inspect the actual pages. The class and bibliography style are unmodified.

Edit the four TikZ files in the figures directory with shared `styles.tex`. The curve is calculated from the gate formula. Figure compilation uses standalone, TikZ and arrows.meta. The earlier SVG assets and the root figure generator describe the previous draft and are inactive.

Run python scripts/paper_tables.py at the project root with pandas installed to regenerate sections/scores.tex, sections/ablation_scores.tex and figures/paired.tex from the checked aggregate results. Then rebuild the paired figure as above. See [the evidence guide](../results/market_study/README.md). The independent source archive includes the paper inputs and aggregate evidence. The full repository also supplies experiment programs. Earlier experiments.tex and results.tex files in the local archive are inactive. Do not use their placeholders for the completed evaluation.
