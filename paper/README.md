# IEEE RA-L Manuscript (`Selective Routine Flow`)

This directory contains the complete **8-page (6+2) IEEE Robotics and Automation Letters (`IEEEtran`, journal twoside)** manuscript, bibliography, reproducible figure generator, vector figures, and compiled PDF.

## Files
- [`main.tex`](main.tex): Complete IEEE RA-L manuscript source (8 pages, zero overfull hboxes, zero undefined references).
- [`references.bib`](references.bib): Verified BibTeX citations (`IEEEtran.bst`).
- [`main.pdf`](main.pdf): Compiled 8-page IEEE RA-L preprint PDF.
- [`generate_paper_figures.py`](generate_paper_figures.py): Deterministic script regenerating `figures/fig1_teaser.pdf`, `fig2_architecture.pdf`, `fig3_b2_case.pdf`, and `fig4_voi_and_scaling.pdf` directly from the sealed `results/` JSON archives and `assets/virtualhome/renders/`.

## Rebuild
```bash
# Regenerate all 4 figures from sealed results/
python3 generate_paper_figures.py

# Compile with Tectonic (or standard pdflatex + bibtex / Overleaf)
tectonic main.tex
```
