# VMI • IEEE Access working paper, 29 December 2026

The active entry point is `main.tex`. The draft includes the methodology, a synthetic implementation check and the references. Review `vmi_draft.pdf`. The original class, style, fonts and logo came from the project's IEEE Access template (see `template-provenance.json`). Author information and the manuscript DOI are intentionally unassigned.

Build from this directory in PowerShell with MiKTeX or TeX Live. The three vector PDFs are included. Regeneration is needed only if the TikZ sources change. The commands below build the figures first, keeping PGF's calendar and color handling separate from the official class.

```powershell
New-Item -ItemType Directory -Force build
Push-Location figures
foreach ($name in @('timing','model','bound')) {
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

Edit `figures/timing.tex`, `model.tex` and `bound.tex` with shared `styles.tex`. The curve is calculated from the gate formula. Figure compilation uses standalone, TikZ and arrows.meta. The earlier SVG assets and the root figure generator describe the previous draft and are inactive.

The manuscript package contains the active inputs only. In the full workspace the archived `experiments.tex` and `results.tex` are preserved for later work. Do not enable them verbatim. The current methods already include evaluation design. Later evidence integration requires author review and measured results. No licensed data, weights or experiment programs are included in the paper package.
